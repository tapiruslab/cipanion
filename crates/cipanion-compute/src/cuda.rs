//! Zero-dependency dynamic NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) & PTX JIT backend.
//!
//! Dynamically resolves the CUDA Driver API at runtime through the OS loader (`LoadLibraryA` on
//! Windows, `dlopen` on Linux) and JIT-compiles embedded PTX assembly kernels (`sm_50`+) directly
//! inside the NVIDIA display driver—requiring **zero external Cargo crates** and **no CUDA Toolkit
//! (`nvcc`) at build time**.

#![allow(clippy::manual_c_str_literals)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::quant::{dequantize_row, row_byte_size};

type CUresult = i32;
type CUdevice = i32;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUgraph = *mut c_void;
type CUgraphExec = *mut c_void;
type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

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
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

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
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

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
    setp.lt.u32 %p_dz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %d, %d_em;
    mul.f32 %d, %d, 0f33800000;
    mov.b32 %d_lo, %d;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dz;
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
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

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
    setp.lt.u32 %p_dz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %d, %d_em;
    mul.f32 %d, %d, 0f33800000;
    mov.b32 %d_lo, %d;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dz;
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

.visible .entry cipanion_matvec_q4_k(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp_u32;
    .reg .b16 %d_h, %dm_h;
    .reg .u32 %qbyte, %q_lo, %q_hi, %x_idx, %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %qs_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64;
    .reg .f32 %acc, %d, %dmin, %d1, %min1, %d2, %min2, %q1f, %q2f, %xl, %xh, %term, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 144;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q4k_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4k_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 144;
    add.u64 %blk_ptr, %w_base, %tmp64;

    // Native hardware FP16 decode for d and dmin + vectorized 3x u32 load for all 12 scale bytes.
    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 2];
    cvt.f32.f16 %dmin, %dm_h;

    ld.global.u32 %u0, [%blk_ptr + 4];
    ld.global.u32 %u1, [%blk_ptr + 8];
    ld.global.u32 %u2, [%blk_ptr + 12];

    add.u64 %qs_ptr, %blk_ptr, 16;
    add.u64 %qs_ptr, %qs_ptr, %lane64;

    shl.b32 %x_idx, %blk, 8;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    // Chunk 0 (is=0,1): sc1=s0&63, m1=s4&63, sc2=s1&63, m2=s5&63
    and.b32 %sc1, %u0, 63;
    and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    ld.global.f32 %xl, [%x_ptr]; ld.global.f32 %xh, [%x_ptr + 128];
    mul.f32 %term, %d1, %q1f; sub.f32 %term, %term, %min1; fma.rn.f32 %acc, %xl, %term, %acc;
    mul.f32 %term, %d2, %q2f; sub.f32 %term, %term, %min2; fma.rn.f32 %acc, %xh, %term, %acc;

    // Chunk 1 (is=2,3): sc1=s2&63, m1=s6&63, sc2=s3&63, m2=s7&63
    shr.b32 %sc1, %u0, 16; and.b32 %sc1, %sc1, 63;
    shr.b32 %m1, %u1, 16; and.b32 %m1, %m1, 63;
    shr.b32 %sc2, %u0, 24; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 24; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 32];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    ld.global.f32 %xl, [%x_ptr + 256]; ld.global.f32 %xh, [%x_ptr + 384];
    mul.f32 %term, %d1, %q1f; sub.f32 %term, %term, %min1; fma.rn.f32 %acc, %xl, %term, %acc;
    mul.f32 %term, %d2, %q2f; sub.f32 %term, %term, %min2; fma.rn.f32 %acc, %xh, %term, %acc;

    // Chunk 2 (is=4,5): s8/s9 low+high nibbles combined with top 2 bits of s0/s1 and s4/s5
    and.b32 %sc1, %u2, 15;
    shr.b32 %tmp_u32, %u0, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 4; and.b32 %m1, %m1, 15;
    shr.b32 %tmp_u32, %u1, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 8; and.b32 %sc2, %sc2, 15;
    shr.b32 %tmp_u32, %u0, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 12; and.b32 %m2, %m2, 15;
    shr.b32 %tmp_u32, %u1, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 64];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    ld.global.f32 %xl, [%x_ptr + 512]; ld.global.f32 %xh, [%x_ptr + 640];
    mul.f32 %term, %d1, %q1f; sub.f32 %term, %term, %min1; fma.rn.f32 %acc, %xl, %term, %acc;
    mul.f32 %term, %d2, %q2f; sub.f32 %term, %term, %min2; fma.rn.f32 %acc, %xh, %term, %acc;

    // Chunk 3 (is=6,7): s10/s11 low+high nibbles combined with top 2 bits of s2/s3 and s6/s7
    shr.b32 %sc1, %u2, 16; and.b32 %sc1, %sc1, 15;
    shr.b32 %tmp_u32, %u0, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 20; and.b32 %m1, %m1, 15;
    shr.b32 %tmp_u32, %u1, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 24; and.b32 %sc2, %sc2, 15;
    shr.b32 %tmp_u32, %u0, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 28; and.b32 %m2, %m2, 15;
    shr.b32 %tmp_u32, %u1, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 96];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    ld.global.f32 %xl, [%x_ptr + 768]; ld.global.f32 %xh, [%x_ptr + 896];
    mul.f32 %term, %d1, %q1f; sub.f32 %term, %term, %min1; fma.rn.f32 %acc, %xl, %term, %acc;
    mul.f32 %term, %d2, %q2f; sub.f32 %term, %term, %min2; fma.rn.f32 %acc, %xh, %term, %acc;

    add.u32 %blk, %blk, 1;
    bra L_q4k_blk_loop;

L_q4k_reduce:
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

.visible .entry cipanion_matvec_q6_k(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_h_loop;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %half, %is, %ql0, %ql1, %qh_b, %tmp_u32, %q1_u, %q2_u, %q3_u, %q4_u, %x_idx;
    .reg .b16 %d_h;
    .reg .u32 %acc_b, %shfl_b;
    .reg .s32 %q1_s, %q2_s, %q3_s, %q4_s, %s1_i, %s2_i, %s3_i, %s4_i;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %ql_ptr, %qh_ptr, %sc_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64;
    .reg .f32 %acc, %d, %blk_sum, %f_q, %f_sc, %f_x, %term, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 210;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %is, %lane_id, 4;
    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q6k_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q6k_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 210;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 208];
    cvt.f32.f16 %d, %d_h;

    mov.f32 %blk_sum, 0f00000000;
    mov.u32 %half, 0;

L_q6k_half_loop:
    setp.lt.u32 %p_h_loop, %half, 2;
    @!%p_h_loop bra L_q6k_blk_accum;

    shl.b32 %tmp_u32, %half, 6;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %ql_ptr, %blk_ptr, %tmp64;
    add.u64 %ql_ptr, %ql_ptr, %lane64;
    ld.global.u8 %ql0, [%ql_ptr];
    ld.global.u8 %ql1, [%ql_ptr + 32];

    shl.b32 %tmp_u32, %half, 5;
    add.u32 %tmp_u32, %tmp_u32, 128;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qh_ptr, %blk_ptr, %tmp64;
    add.u64 %qh_ptr, %qh_ptr, %lane64;
    ld.global.u8 %qh_b, [%qh_ptr];

    shl.b32 %tmp_u32, %half, 3;
    add.u32 %tmp_u32, %tmp_u32, 192;
    add.u32 %tmp_u32, %tmp_u32, %is;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %sc_ptr, %blk_ptr, %tmp64;
    ld.global.s8 %s1_i, [%sc_ptr];
    ld.global.s8 %s2_i, [%sc_ptr + 2];
    ld.global.s8 %s3_i, [%sc_ptr + 4];
    ld.global.s8 %s4_i, [%sc_ptr + 6];

    and.b32 %q1_u, %ql0, 15;
    and.b32 %tmp_u32, %qh_b, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q1_u, %q1_u, %tmp_u32;
    mov.b32 %q1_s, %q1_u;
    sub.s32 %q1_s, %q1_s, 32;

    and.b32 %q2_u, %ql1, 15;
    shr.b32 %tmp_u32, %qh_b, 2;
    and.b32 %tmp_u32, %tmp_u32, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q2_u, %q2_u, %tmp_u32;
    mov.b32 %q2_s, %q2_u;
    sub.s32 %q2_s, %q2_s, 32;

    shr.b32 %q3_u, %ql0, 4;
    shr.b32 %tmp_u32, %qh_b, 4;
    and.b32 %tmp_u32, %tmp_u32, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q3_u, %q3_u, %tmp_u32;
    mov.b32 %q3_s, %q3_u;
    sub.s32 %q3_s, %q3_s, 32;

    shr.b32 %q4_u, %ql1, 4;
    shr.b32 %tmp_u32, %qh_b, 6;
    and.b32 %tmp_u32, %tmp_u32, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q4_u, %q4_u, %tmp_u32;
    mov.b32 %q4_s, %q4_u;
    sub.s32 %q4_s, %q4_s, 32;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp_u32, %half, 7;
    add.u32 %x_idx, %x_idx, %tmp_u32;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    ld.global.f32 %f_x, [%x_ptr];
    cvt.rn.f32.s32 %f_sc, %s1_i;
    cvt.rn.f32.s32 %f_q, %q1_s;
    mul.f32 %term, %f_sc, %f_q;
    fma.rn.f32 %blk_sum, %term, %f_x, %blk_sum;

    ld.global.f32 %f_x, [%x_ptr + 128];
    cvt.rn.f32.s32 %f_sc, %s2_i;
    cvt.rn.f32.s32 %f_q, %q2_s;
    mul.f32 %term, %f_sc, %f_q;
    fma.rn.f32 %blk_sum, %term, %f_x, %blk_sum;

    ld.global.f32 %f_x, [%x_ptr + 256];
    cvt.rn.f32.s32 %f_sc, %s3_i;
    cvt.rn.f32.s32 %f_q, %q3_s;
    mul.f32 %term, %f_sc, %f_q;
    fma.rn.f32 %blk_sum, %term, %f_x, %blk_sum;

    ld.global.f32 %f_x, [%x_ptr + 384];
    cvt.rn.f32.s32 %f_sc, %s4_i;
    cvt.rn.f32.s32 %f_q, %q4_s;
    mul.f32 %term, %f_sc, %f_q;
    fma.rn.f32 %blk_sum, %term, %f_x, %blk_sum;

    add.u32 %half, %half, 1;
    bra L_q6k_half_loop;

L_q6k_blk_accum:
    fma.rn.f32 %acc, %d, %blk_sum, %acc;
    add.u32 %blk, %blk, 1;
    bra L_q6k_blk_loop;

L_q6k_reduce:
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

.visible .entry cipanion_matmul_q4_k_b16(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp_u32, %qbyte, %q_lo, %q_hi, %x_idx;
    .reg .b16 %d_h, %dm_h;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %qs_ptr, %x_ptr, %xp, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64, %x_stride, %y_stride;
    .reg .f32 %d, %dmin, %d1, %min1, %d2, %min2, %q1f, %q2f, %w1, %w2, %xl, %xh, %shfl_v;
    .reg .f32 %acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    cvt.u64.u32 %x_stride, %cols;
    shl.b64 %x_stride, %x_stride, 2;
    cvt.u64.u32 %y_stride, %rows;
    shl.b64 %y_stride, %y_stride, 2;

    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 144;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000; mov.f32 %acc2, 0f00000000; mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000; mov.f32 %acc5, 0f00000000; mov.f32 %acc6, 0f00000000; mov.f32 %acc7, 0f00000000;
    mov.f32 %acc8, 0f00000000; mov.f32 %acc9, 0f00000000; mov.f32 %acc10, 0f00000000; mov.f32 %acc11, 0f00000000;
    mov.f32 %acc12, 0f00000000; mov.f32 %acc13, 0f00000000; mov.f32 %acc14, 0f00000000; mov.f32 %acc15, 0f00000000;
    mov.u32 %blk, 0;

L_q4k16_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4k16_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 144;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 2];
    cvt.f32.f16 %dmin, %dm_h;

    ld.global.u32 %u0, [%blk_ptr + 4];
    ld.global.u32 %u1, [%blk_ptr + 8];
    ld.global.u32 %u2, [%blk_ptr + 12];

    add.u64 %qs_ptr, %blk_ptr, 16;
    add.u64 %qs_ptr, %qs_ptr, %lane64;

    shl.b32 %x_idx, %blk, 8;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    // Chunk 0
    and.b32 %sc1, %u0, 63; and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    mov.u64 %xp, %x_ptr;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc8, %xl, %w1, %acc8; fma.rn.f32 %acc8, %xh, %w2, %acc8; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc9, %xl, %w1, %acc9; fma.rn.f32 %acc9, %xh, %w2, %acc9; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc10, %xl, %w1, %acc10; fma.rn.f32 %acc10, %xh, %w2, %acc10; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc11, %xl, %w1, %acc11; fma.rn.f32 %acc11, %xh, %w2, %acc11; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc12, %xl, %w1, %acc12; fma.rn.f32 %acc12, %xh, %w2, %acc12; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc13, %xl, %w1, %acc13; fma.rn.f32 %acc13, %xh, %w2, %acc13; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc14, %xl, %w1, %acc14; fma.rn.f32 %acc14, %xh, %w2, %acc14; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc15, %xl, %w1, %acc15; fma.rn.f32 %acc15, %xh, %w2, %acc15;

    // Chunk 1
    shr.b32 %sc1, %u0, 16; and.b32 %sc1, %sc1, 63;
    shr.b32 %m1, %u1, 16; and.b32 %m1, %m1, 63;
    shr.b32 %sc2, %u0, 24; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 24; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 32];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    add.u64 %xp, %x_ptr, 256;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc8, %xl, %w1, %acc8; fma.rn.f32 %acc8, %xh, %w2, %acc8; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc9, %xl, %w1, %acc9; fma.rn.f32 %acc9, %xh, %w2, %acc9; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc10, %xl, %w1, %acc10; fma.rn.f32 %acc10, %xh, %w2, %acc10; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc11, %xl, %w1, %acc11; fma.rn.f32 %acc11, %xh, %w2, %acc11; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc12, %xl, %w1, %acc12; fma.rn.f32 %acc12, %xh, %w2, %acc12; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc13, %xl, %w1, %acc13; fma.rn.f32 %acc13, %xh, %w2, %acc13; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc14, %xl, %w1, %acc14; fma.rn.f32 %acc14, %xh, %w2, %acc14; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc15, %xl, %w1, %acc15; fma.rn.f32 %acc15, %xh, %w2, %acc15;

    // Chunk 2
    and.b32 %sc1, %u2, 15; shr.b32 %tmp_u32, %u0, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 4; and.b32 %m1, %m1, 15; shr.b32 %tmp_u32, %u1, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 8; and.b32 %sc2, %sc2, 15; shr.b32 %tmp_u32, %u0, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 12; and.b32 %m2, %m2, 15; shr.b32 %tmp_u32, %u1, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 64];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    add.u64 %xp, %x_ptr, 512;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc8, %xl, %w1, %acc8; fma.rn.f32 %acc8, %xh, %w2, %acc8; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc9, %xl, %w1, %acc9; fma.rn.f32 %acc9, %xh, %w2, %acc9; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc10, %xl, %w1, %acc10; fma.rn.f32 %acc10, %xh, %w2, %acc10; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc11, %xl, %w1, %acc11; fma.rn.f32 %acc11, %xh, %w2, %acc11; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc12, %xl, %w1, %acc12; fma.rn.f32 %acc12, %xh, %w2, %acc12; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc13, %xl, %w1, %acc13; fma.rn.f32 %acc13, %xh, %w2, %acc13; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc14, %xl, %w1, %acc14; fma.rn.f32 %acc14, %xh, %w2, %acc14; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc15, %xl, %w1, %acc15; fma.rn.f32 %acc15, %xh, %w2, %acc15;

    // Chunk 3
    shr.b32 %sc1, %u2, 16; and.b32 %sc1, %sc1, 15; shr.b32 %tmp_u32, %u0, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 20; and.b32 %m1, %m1, 15; shr.b32 %tmp_u32, %u1, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 24; and.b32 %sc2, %sc2, 15; shr.b32 %tmp_u32, %u0, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 28; and.b32 %m2, %m2, 15; shr.b32 %tmp_u32, %u1, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 96];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    add.u64 %xp, %x_ptr, 768;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc8, %xl, %w1, %acc8; fma.rn.f32 %acc8, %xh, %w2, %acc8; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc9, %xl, %w1, %acc9; fma.rn.f32 %acc9, %xh, %w2, %acc9; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc10, %xl, %w1, %acc10; fma.rn.f32 %acc10, %xh, %w2, %acc10; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc11, %xl, %w1, %acc11; fma.rn.f32 %acc11, %xh, %w2, %acc11; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc12, %xl, %w1, %acc12; fma.rn.f32 %acc12, %xh, %w2, %acc12; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc13, %xl, %w1, %acc13; fma.rn.f32 %acc13, %xh, %w2, %acc13; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc14, %xl, %w1, %acc14; fma.rn.f32 %acc14, %xh, %w2, %acc14; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc15, %xl, %w1, %acc15; fma.rn.f32 %acc15, %xh, %w2, %acc15;

    add.u32 %blk, %blk, 1;
    bra L_q4k16_blk_loop;

L_q4k16_reduce:
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;

    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;

    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;

    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;

    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;

    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;

    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;

    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;

    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;

    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;

    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;

    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;

    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;

    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;

    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;

    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc0; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc1; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc2; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc3; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc4; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc5; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc6; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc7; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc8; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc9; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc10; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc11; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc12; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc13; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc14; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc15;
    ret;
}

.visible .entry cipanion_matmul_q4_k_b8(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp_u32, %qbyte, %q_lo, %q_hi, %x_idx;
    .reg .b16 %d_h, %dm_h;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %qs_ptr, %x_ptr, %xp, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64, %x_stride, %y_stride;
    .reg .f32 %d, %dmin, %d1, %min1, %d2, %min2, %q1f, %q2f, %w1, %w2, %xl, %xh, %shfl_v;
    .reg .f32 %acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    cvt.u64.u32 %x_stride, %cols;
    shl.b64 %x_stride, %x_stride, 2;
    cvt.u64.u32 %y_stride, %rows;
    shl.b64 %y_stride, %y_stride, 2;

    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 144;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000; mov.f32 %acc2, 0f00000000; mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000; mov.f32 %acc5, 0f00000000; mov.f32 %acc6, 0f00000000; mov.f32 %acc7, 0f00000000;
    mov.u32 %blk, 0;

L_q4k8_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4k8_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 144;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 2];
    cvt.f32.f16 %dmin, %dm_h;

    ld.global.u32 %u0, [%blk_ptr + 4];
    ld.global.u32 %u1, [%blk_ptr + 8];
    ld.global.u32 %u2, [%blk_ptr + 12];

    add.u64 %qs_ptr, %blk_ptr, 16;
    add.u64 %qs_ptr, %qs_ptr, %lane64;

    shl.b32 %x_idx, %blk, 8;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    // Chunk 0
    and.b32 %sc1, %u0, 63; and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    mov.u64 %xp, %x_ptr;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7;

    // Chunk 1
    shr.b32 %sc1, %u0, 16; and.b32 %sc1, %sc1, 63;
    shr.b32 %m1, %u1, 16; and.b32 %m1, %m1, 63;
    shr.b32 %sc2, %u0, 24; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 24; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 32];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    add.u64 %xp, %x_ptr, 256;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7;

    // Chunk 2
    and.b32 %sc1, %u2, 15; shr.b32 %tmp_u32, %u0, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 4; and.b32 %m1, %m1, 15; shr.b32 %tmp_u32, %u1, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 8; and.b32 %sc2, %sc2, 15; shr.b32 %tmp_u32, %u0, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 12; and.b32 %m2, %m2, 15; shr.b32 %tmp_u32, %u1, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 64];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    add.u64 %xp, %x_ptr, 512;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7;

    // Chunk 3
    shr.b32 %sc1, %u2, 16; and.b32 %sc1, %sc1, 15; shr.b32 %tmp_u32, %u0, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 20; and.b32 %m1, %m1, 15; shr.b32 %tmp_u32, %u1, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 24; and.b32 %sc2, %sc2, 15; shr.b32 %tmp_u32, %u0, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 28; and.b32 %m2, %m2, 15; shr.b32 %tmp_u32, %u1, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 96];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2;
    add.u64 %xp, %x_ptr, 768;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc0, %xl, %w1, %acc0; fma.rn.f32 %acc0, %xh, %w2, %acc0; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc1, %xl, %w1, %acc1; fma.rn.f32 %acc1, %xh, %w2, %acc1; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc2, %xl, %w1, %acc2; fma.rn.f32 %acc2, %xh, %w2, %acc2; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc3, %xl, %w1, %acc3; fma.rn.f32 %acc3, %xh, %w2, %acc3; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc4, %xl, %w1, %acc4; fma.rn.f32 %acc4, %xh, %w2, %acc4; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc5, %xl, %w1, %acc5; fma.rn.f32 %acc5, %xh, %w2, %acc5; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc6, %xl, %w1, %acc6; fma.rn.f32 %acc6, %xh, %w2, %acc6; add.u64 %xp, %xp, %x_stride;
    ld.global.f32 %xl, [%xp]; ld.global.f32 %xh, [%xp + 128]; fma.rn.f32 %acc7, %xl, %w1, %acc7; fma.rn.f32 %acc7, %xh, %w2, %acc7;

    add.u32 %blk, %blk, 1;
    bra L_q4k8_blk_loop;

L_q4k8_reduce:
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;

    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;

    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;

    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;

    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;

    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;

    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;

    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc0; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc1; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc2; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc3; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc4; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc5; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc6; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc7;
    ret;
}

.visible .entry cipanion_matmul_q6_k_b16(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_h_loop;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %half, %is, %ql0, %ql1, %qh_b, %tmp_u32, %q1_u, %q2_u, %q3_u, %q4_u, %x_idx;
    .reg .b16 %d_h;
    .reg .b32 %acc_b, %shfl_b;
    .reg .s32 %q1_s, %q2_s, %q3_s, %q4_s, %s1_i, %s2_i, %s3_i, %s4_i;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %ql_ptr, %qh_ptr, %sc_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64, %x_stride, %y_stride;
    .reg .f32 %d, %f_q, %f_sc, %f_x, %t1, %t2, %t3, %t4, %shfl_v;
    .reg .f32 %bs0, %bs1, %bs2, %bs3, %bs4, %bs5, %bs6, %bs7, %bs8, %bs9, %bs10, %bs11, %bs12, %bs13, %bs14, %bs15;
    .reg .f32 %acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    cvt.u64.u32 %x_stride, %cols;
    shl.b64 %x_stride, %x_stride, 2;
    cvt.u64.u32 %y_stride, %rows;
    shl.b64 %y_stride, %y_stride, 2;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 210;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %is, %lane_id, 4;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000; mov.f32 %acc2, 0f00000000; mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000; mov.f32 %acc5, 0f00000000; mov.f32 %acc6, 0f00000000; mov.f32 %acc7, 0f00000000;
    mov.f32 %acc8, 0f00000000; mov.f32 %acc9, 0f00000000; mov.f32 %acc10, 0f00000000; mov.f32 %acc11, 0f00000000;
    mov.f32 %acc12, 0f00000000; mov.f32 %acc13, 0f00000000; mov.f32 %acc14, 0f00000000; mov.f32 %acc15, 0f00000000;
    mov.u32 %blk, 0;

L_q6k16_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q6k16_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 210;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 208];
    cvt.f32.f16 %d, %d_h;

    mov.f32 %bs0, 0f00000000; mov.f32 %bs1, 0f00000000; mov.f32 %bs2, 0f00000000; mov.f32 %bs3, 0f00000000;
    mov.f32 %bs4, 0f00000000; mov.f32 %bs5, 0f00000000; mov.f32 %bs6, 0f00000000; mov.f32 %bs7, 0f00000000;
    mov.f32 %bs8, 0f00000000; mov.f32 %bs9, 0f00000000; mov.f32 %bs10, 0f00000000; mov.f32 %bs11, 0f00000000;
    mov.f32 %bs12, 0f00000000; mov.f32 %bs13, 0f00000000; mov.f32 %bs14, 0f00000000; mov.f32 %bs15, 0f00000000;
    mov.u32 %half, 0;

L_q6k16_half_loop:
    setp.lt.u32 %p_h_loop, %half, 2;
    @!%p_h_loop bra L_q6k16_blk_accum;

    shl.b32 %tmp_u32, %half, 6;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %ql_ptr, %blk_ptr, %tmp64;
    add.u64 %ql_ptr, %ql_ptr, %lane64;
    ld.global.u8 %ql0, [%ql_ptr];
    ld.global.u8 %ql1, [%ql_ptr + 32];

    shl.b32 %tmp_u32, %half, 5;
    add.u32 %tmp_u32, %tmp_u32, 128;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qh_ptr, %blk_ptr, %tmp64;
    add.u64 %qh_ptr, %qh_ptr, %lane64;
    ld.global.u8 %qh_b, [%qh_ptr];

    shl.b32 %tmp_u32, %half, 3;
    add.u32 %tmp_u32, %tmp_u32, 192;
    add.u32 %tmp_u32, %tmp_u32, %is;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %sc_ptr, %blk_ptr, %tmp64;
    ld.global.s8 %s1_i, [%sc_ptr];
    ld.global.s8 %s2_i, [%sc_ptr + 2];
    ld.global.s8 %s3_i, [%sc_ptr + 4];
    ld.global.s8 %s4_i, [%sc_ptr + 6];

    and.b32 %q1_u, %ql0, 15; and.b32 %tmp_u32, %qh_b, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %q1_u, %q1_u, %tmp_u32; mov.b32 %q1_s, %q1_u; sub.s32 %q1_s, %q1_s, 32;
    and.b32 %q2_u, %ql1, 15; shr.b32 %tmp_u32, %qh_b, 2; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %q2_u, %q2_u, %tmp_u32; mov.b32 %q2_s, %q2_u; sub.s32 %q2_s, %q2_s, 32;
    shr.b32 %q3_u, %ql0, 4; shr.b32 %tmp_u32, %qh_b, 4; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %q3_u, %q3_u, %tmp_u32; mov.b32 %q3_s, %q3_u; sub.s32 %q3_s, %q3_s, 32;
    shr.b32 %q4_u, %ql1, 4; shr.b32 %tmp_u32, %qh_b, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %q4_u, %q4_u, %tmp_u32; mov.b32 %q4_s, %q4_u; sub.s32 %q4_s, %q4_s, 32;

    cvt.rn.f32.s32 %f_sc, %s1_i; cvt.rn.f32.s32 %f_q, %q1_s; mul.f32 %t1, %f_sc, %f_q;
    cvt.rn.f32.s32 %f_sc, %s2_i; cvt.rn.f32.s32 %f_q, %q2_s; mul.f32 %t2, %f_sc, %f_q;
    cvt.rn.f32.s32 %f_sc, %s3_i; cvt.rn.f32.s32 %f_q, %q3_s; mul.f32 %t3, %f_sc, %f_q;
    cvt.rn.f32.s32 %f_sc, %s4_i; cvt.rn.f32.s32 %f_q, %q4_s; mul.f32 %t4, %f_sc, %f_q;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp_u32, %half, 7;
    add.u32 %x_idx, %x_idx, %tmp_u32;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs0, %t1, %f_x, %bs0; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs0, %t2, %f_x, %bs0; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs0, %t3, %f_x, %bs0; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs0, %t4, %f_x, %bs0; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs1, %t1, %f_x, %bs1; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs1, %t2, %f_x, %bs1; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs1, %t3, %f_x, %bs1; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs1, %t4, %f_x, %bs1; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs2, %t1, %f_x, %bs2; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs2, %t2, %f_x, %bs2; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs2, %t3, %f_x, %bs2; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs2, %t4, %f_x, %bs2; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs3, %t1, %f_x, %bs3; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs3, %t2, %f_x, %bs3; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs3, %t3, %f_x, %bs3; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs3, %t4, %f_x, %bs3; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs4, %t1, %f_x, %bs4; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs4, %t2, %f_x, %bs4; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs4, %t3, %f_x, %bs4; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs4, %t4, %f_x, %bs4; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs5, %t1, %f_x, %bs5; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs5, %t2, %f_x, %bs5; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs5, %t3, %f_x, %bs5; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs5, %t4, %f_x, %bs5; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs6, %t1, %f_x, %bs6; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs6, %t2, %f_x, %bs6; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs6, %t3, %f_x, %bs6; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs6, %t4, %f_x, %bs6; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs7, %t1, %f_x, %bs7; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs7, %t2, %f_x, %bs7; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs7, %t3, %f_x, %bs7; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs7, %t4, %f_x, %bs7; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs8, %t1, %f_x, %bs8; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs8, %t2, %f_x, %bs8; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs8, %t3, %f_x, %bs8; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs8, %t4, %f_x, %bs8; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs9, %t1, %f_x, %bs9; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs9, %t2, %f_x, %bs9; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs9, %t3, %f_x, %bs9; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs9, %t4, %f_x, %bs9; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs10, %t1, %f_x, %bs10; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs10, %t2, %f_x, %bs10; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs10, %t3, %f_x, %bs10; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs10, %t4, %f_x, %bs10; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs11, %t1, %f_x, %bs11; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs11, %t2, %f_x, %bs11; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs11, %t3, %f_x, %bs11; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs11, %t4, %f_x, %bs11; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs12, %t1, %f_x, %bs12; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs12, %t2, %f_x, %bs12; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs12, %t3, %f_x, %bs12; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs12, %t4, %f_x, %bs12; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs13, %t1, %f_x, %bs13; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs13, %t2, %f_x, %bs13; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs13, %t3, %f_x, %bs13; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs13, %t4, %f_x, %bs13; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs14, %t1, %f_x, %bs14; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs14, %t2, %f_x, %bs14; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs14, %t3, %f_x, %bs14; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs14, %t4, %f_x, %bs14; add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs15, %t1, %f_x, %bs15; ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs15, %t2, %f_x, %bs15; ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs15, %t3, %f_x, %bs15; ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs15, %t4, %f_x, %bs15;

    add.u32 %half, %half, 1;
    bra L_q6k16_half_loop;

L_q6k16_blk_accum:
    fma.rn.f32 %acc0, %d, %bs0, %acc0; fma.rn.f32 %acc1, %d, %bs1, %acc1;
    fma.rn.f32 %acc2, %d, %bs2, %acc2; fma.rn.f32 %acc3, %d, %bs3, %acc3;
    fma.rn.f32 %acc4, %d, %bs4, %acc4; fma.rn.f32 %acc5, %d, %bs5, %acc5;
    fma.rn.f32 %acc6, %d, %bs6, %acc6; fma.rn.f32 %acc7, %d, %bs7, %acc7;
    fma.rn.f32 %acc8, %d, %bs8, %acc8; fma.rn.f32 %acc9, %d, %bs9, %acc9;
    fma.rn.f32 %acc10, %d, %bs10, %acc10; fma.rn.f32 %acc11, %d, %bs11, %acc11;
    fma.rn.f32 %acc12, %d, %bs12, %acc12; fma.rn.f32 %acc13, %d, %bs13, %acc13;
    fma.rn.f32 %acc14, %d, %bs14, %acc14; fma.rn.f32 %acc15, %d, %bs15, %acc15;
    add.u32 %blk, %blk, 1;
    bra L_q6k16_blk_loop;

L_q6k16_reduce:
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;

    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;

    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;

    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;

    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;

    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;

    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;

    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;

    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;
    mov.b32 %acc_b, %acc8; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc8, %acc8, %shfl_v;

    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;
    mov.b32 %acc_b, %acc9; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc9, %acc9, %shfl_v;

    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;
    mov.b32 %acc_b, %acc10; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc10, %acc10, %shfl_v;

    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;
    mov.b32 %acc_b, %acc11; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc11, %acc11, %shfl_v;

    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;
    mov.b32 %acc_b, %acc12; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc12, %acc12, %shfl_v;

    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;
    mov.b32 %acc_b, %acc13; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc13, %acc13, %shfl_v;

    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;
    mov.b32 %acc_b, %acc14; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc14, %acc14, %shfl_v;

    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;
    mov.b32 %acc_b, %acc15; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc15, %acc15, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc0; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc1; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc2; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc3; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc4; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc5; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc6; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc7; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc8; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc9; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc10; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc11; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc12; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc13; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc14; add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc15;
    ret;
}

.visible .entry cipanion_matmul_q6_k_b8(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_h_loop;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %half, %is, %ql0, %ql1, %qh_b, %tmp_u32, %q1_u, %q2_u, %q3_u, %q4_u, %x_idx;
    .reg .b16 %d_h;
    .reg .b32 %acc_b, %shfl_b;
    .reg .s32 %q1_s, %q2_s, %q3_s, %q4_s, %s1_i, %s2_i, %s3_i, %s4_i;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %ql_ptr, %qh_ptr, %sc_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64, %x_stride, %y_stride;
    .reg .f32 %d, %f_q, %f_sc, %f_x, %t1, %t2, %t3, %t4, %shfl_v;
    .reg .f32 %bs0, %bs1, %bs2, %bs3, %bs4, %bs5, %bs6, %bs7;
    .reg .f32 %acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    cvt.u64.u32 %x_stride, %cols;
    shl.b64 %x_stride, %x_stride, 2;
    cvt.u64.u32 %y_stride, %rows;
    shl.b64 %y_stride, %y_stride, 2;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 210;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %is, %lane_id, 4;
    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.f32 %acc2, 0f00000000;
    mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000;
    mov.f32 %acc5, 0f00000000;
    mov.f32 %acc6, 0f00000000;
    mov.f32 %acc7, 0f00000000;
    mov.u32 %blk, 0;

L_q6k8_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q6k8_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 210;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 208];
    cvt.f32.f16 %d, %d_h;

    mov.f32 %bs0, 0f00000000;
    mov.f32 %bs1, 0f00000000;
    mov.f32 %bs2, 0f00000000;
    mov.f32 %bs3, 0f00000000;
    mov.f32 %bs4, 0f00000000;
    mov.f32 %bs5, 0f00000000;
    mov.f32 %bs6, 0f00000000;
    mov.f32 %bs7, 0f00000000;
    mov.u32 %half, 0;

L_q6k8_half_loop:
    setp.lt.u32 %p_h_loop, %half, 2;
    @!%p_h_loop bra L_q6k8_blk_accum;

    shl.b32 %tmp_u32, %half, 6;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %ql_ptr, %blk_ptr, %tmp64;
    add.u64 %ql_ptr, %ql_ptr, %lane64;
    ld.global.u8 %ql0, [%ql_ptr];
    ld.global.u8 %ql1, [%ql_ptr + 32];

    shl.b32 %tmp_u32, %half, 5;
    add.u32 %tmp_u32, %tmp_u32, 128;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qh_ptr, %blk_ptr, %tmp64;
    add.u64 %qh_ptr, %qh_ptr, %lane64;
    ld.global.u8 %qh_b, [%qh_ptr];

    shl.b32 %tmp_u32, %half, 3;
    add.u32 %tmp_u32, %tmp_u32, 192;
    add.u32 %tmp_u32, %tmp_u32, %is;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %sc_ptr, %blk_ptr, %tmp64;
    ld.global.s8 %s1_i, [%sc_ptr];
    ld.global.s8 %s2_i, [%sc_ptr + 2];
    ld.global.s8 %s3_i, [%sc_ptr + 4];
    ld.global.s8 %s4_i, [%sc_ptr + 6];

    and.b32 %q1_u, %ql0, 15;
    and.b32 %tmp_u32, %qh_b, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q1_u, %q1_u, %tmp_u32;
    mov.b32 %q1_s, %q1_u;
    sub.s32 %q1_s, %q1_s, 32;

    and.b32 %q2_u, %ql1, 15;
    shr.b32 %tmp_u32, %qh_b, 2;
    and.b32 %tmp_u32, %tmp_u32, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q2_u, %q2_u, %tmp_u32;
    mov.b32 %q2_s, %q2_u;
    sub.s32 %q2_s, %q2_s, 32;

    shr.b32 %q3_u, %ql0, 4;
    shr.b32 %tmp_u32, %qh_b, 4;
    and.b32 %tmp_u32, %tmp_u32, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q3_u, %q3_u, %tmp_u32;
    mov.b32 %q3_s, %q3_u;
    sub.s32 %q3_s, %q3_s, 32;

    shr.b32 %q4_u, %ql1, 4;
    shr.b32 %tmp_u32, %qh_b, 6;
    and.b32 %tmp_u32, %tmp_u32, 3;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %q4_u, %q4_u, %tmp_u32;
    mov.b32 %q4_s, %q4_u;
    sub.s32 %q4_s, %q4_s, 32;

    cvt.rn.f32.s32 %f_sc, %s1_i; cvt.rn.f32.s32 %f_q, %q1_s; mul.f32 %t1, %f_sc, %f_q;
    cvt.rn.f32.s32 %f_sc, %s2_i; cvt.rn.f32.s32 %f_q, %q2_s; mul.f32 %t2, %f_sc, %f_q;
    cvt.rn.f32.s32 %f_sc, %s3_i; cvt.rn.f32.s32 %f_q, %q3_s; mul.f32 %t3, %f_sc, %f_q;
    cvt.rn.f32.s32 %f_sc, %s4_i; cvt.rn.f32.s32 %f_q, %q4_s; mul.f32 %t4, %f_sc, %f_q;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp_u32, %half, 7;
    add.u32 %x_idx, %x_idx, %tmp_u32;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs0, %t1, %f_x, %bs0;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs0, %t2, %f_x, %bs0;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs0, %t3, %f_x, %bs0;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs0, %t4, %f_x, %bs0;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs1, %t1, %f_x, %bs1;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs1, %t2, %f_x, %bs1;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs1, %t3, %f_x, %bs1;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs1, %t4, %f_x, %bs1;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs2, %t1, %f_x, %bs2;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs2, %t2, %f_x, %bs2;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs2, %t3, %f_x, %bs2;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs2, %t4, %f_x, %bs2;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs3, %t1, %f_x, %bs3;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs3, %t2, %f_x, %bs3;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs3, %t3, %f_x, %bs3;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs3, %t4, %f_x, %bs3;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs4, %t1, %f_x, %bs4;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs4, %t2, %f_x, %bs4;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs4, %t3, %f_x, %bs4;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs4, %t4, %f_x, %bs4;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs5, %t1, %f_x, %bs5;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs5, %t2, %f_x, %bs5;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs5, %t3, %f_x, %bs5;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs5, %t4, %f_x, %bs5;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs6, %t1, %f_x, %bs6;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs6, %t2, %f_x, %bs6;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs6, %t3, %f_x, %bs6;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs6, %t4, %f_x, %bs6;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %f_x, [%x_ptr]; fma.rn.f32 %bs7, %t1, %f_x, %bs7;
    ld.global.f32 %f_x, [%x_ptr + 128]; fma.rn.f32 %bs7, %t2, %f_x, %bs7;
    ld.global.f32 %f_x, [%x_ptr + 256]; fma.rn.f32 %bs7, %t3, %f_x, %bs7;
    ld.global.f32 %f_x, [%x_ptr + 384]; fma.rn.f32 %bs7, %t4, %f_x, %bs7;

    add.u32 %half, %half, 1;
    bra L_q6k8_half_loop;

L_q6k8_blk_accum:
    fma.rn.f32 %acc0, %d, %bs0, %acc0;
    fma.rn.f32 %acc1, %d, %bs1, %acc1;
    fma.rn.f32 %acc2, %d, %bs2, %acc2;
    fma.rn.f32 %acc3, %d, %bs3, %acc3;
    fma.rn.f32 %acc4, %d, %bs4, %acc4;
    fma.rn.f32 %acc5, %d, %bs5, %acc5;
    fma.rn.f32 %acc6, %d, %bs6, %acc6;
    fma.rn.f32 %acc7, %d, %bs7, %acc7;
    add.u32 %blk, %blk, 1;
    bra L_q6k8_blk_loop;

L_q6k8_reduce:
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;
    mov.b32 %acc_b, %acc0; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc0, %acc0, %shfl_v;

    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;
    mov.b32 %acc_b, %acc1; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc1, %acc1, %shfl_v;

    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;
    mov.b32 %acc_b, %acc2; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc2, %acc2, %shfl_v;

    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;
    mov.b32 %acc_b, %acc3; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc3, %acc3, %shfl_v;

    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;
    mov.b32 %acc_b, %acc4; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc4, %acc4, %shfl_v;

    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;
    mov.b32 %acc_b, %acc5; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc5, %acc5, %shfl_v;

    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;
    mov.b32 %acc_b, %acc6; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc6, %acc6, %shfl_v;

    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;
    mov.b32 %acc_b, %acc7; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc7, %acc7, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc0;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc1;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc2;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc3;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc4;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc5;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc6;
    add.u64 %y_ptr, %y_ptr, %y_stride;
    st.global.f32 [%y_ptr], %acc7;
    ret;
}

.visible .entry cipanion_matvec_f16(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %col, %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %w_ptr, %x_ptr, %y_ptr, %col64, %rows64, %cols64;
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
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    cvt.u64.u32 %rows64, %row;
    cvt.u64.u32 %cols64, %cols;
    mul.lo.u64 %row_off, %rows64, %cols64;
    shl.b64 %row_off, %row_off, 1;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %col, %lane_id;

L_f16_loop:
    setp.lt.u32 %p_loop, %col, %cols;
    @!%p_loop bra L_f16_reduce;

    cvt.u64.u32 %col64, %col;
    shl.b64 %row_off, %col64, 1;
    add.u64 %w_ptr, %w_base, %row_off;
    ld.global.u8 %d_lo, [%w_ptr];
    ld.global.u8 %d_hi, [%w_ptr + 1];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.lt.u32 %p_dz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %wv, %d_em;
    mul.f32 %wv, %wv, 0f33800000;
    mov.b32 %d_lo, %wv;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %wv, %d_bits;

    shl.b64 %row_off, %col64, 2;
    add.u64 %x_ptr, %x_base, %row_off;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %col, %col, 32;
    bra L_f16_loop;

L_f16_reduce:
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

.visible .entry cipanion_matvec_q5_0(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %byte_idx, %shift, %qbyte, %x_idx, %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .u32 %qh0, %qh1, %qh2, %qh3, %qh, %xh;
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
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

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
    mul.lo.u64 %row_off, %row_off, 22;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q5_0_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q5_0_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 22;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u8 %d_lo, [%blk_ptr];
    ld.global.u8 %d_hi, [%blk_ptr + 1];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.lt.u32 %p_dz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %d, %d_em;
    mul.f32 %d, %d, 0f33800000;
    mov.b32 %d_lo, %d;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %d, %d_bits;

    ld.global.u8 %qh0, [%blk_ptr + 2];
    ld.global.u8 %qh1, [%blk_ptr + 3];
    ld.global.u8 %qh2, [%blk_ptr + 4];
    ld.global.u8 %qh3, [%blk_ptr + 5];
    shl.b32 %qh1, %qh1, 8;
    shl.b32 %qh2, %qh2, 16;
    shl.b32 %qh3, %qh3, 24;
    or.b32 %qh, %qh0, %qh1;
    or.b32 %qh, %qh, %qh2;
    or.b32 %qh, %qh, %qh3;
    shr.u32 %xh, %qh, %lane_id;
    and.b32 %xh, %xh, 1;
    shl.b32 %xh, %xh, 4;

    add.u64 %q_ptr, %blk_ptr, 6;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %qbyte, %qbyte, %shift;
    and.b32 %qbyte, %qbyte, 15;
    or.b32 %qbyte, %qbyte, %xh;
    mov.b32 %q_s32, %qbyte;
    sub.s32 %q_s32, %q_s32, 16;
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
    bra L_q5_0_loop;

L_q5_0_reduce:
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

.visible .entry cipanion_matvec_q5_1(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz, %p_mz;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %byte_idx, %shift, %qbyte, %x_idx, %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .u32 %qh0, %qh1, %qh2, %qh3, %qh, %xh;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %q_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %byte_idx64;
    .reg .f32 %acc, %d, %m, %qf, %xv, %term, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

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
    mul.lo.u64 %row_off, %row_off, 24;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q5_1_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q5_1_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 24;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u8 %d_lo, [%blk_ptr];
    ld.global.u8 %d_hi, [%blk_ptr + 1];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.lt.u32 %p_dz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %d, %d_em;
    mul.f32 %d, %d, 0f33800000;
    mov.b32 %d_lo, %d;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %d, %d_bits;

    ld.global.u8 %d_lo, [%blk_ptr + 2];
    ld.global.u8 %d_hi, [%blk_ptr + 3];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.lt.u32 %p_mz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %m, %d_em;
    mul.f32 %m, %m, 0f33800000;
    mov.b32 %d_lo, %m;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_mz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %m, %d_bits;

    ld.global.u8 %qh0, [%blk_ptr + 4];
    ld.global.u8 %qh1, [%blk_ptr + 5];
    ld.global.u8 %qh2, [%blk_ptr + 6];
    ld.global.u8 %qh3, [%blk_ptr + 7];
    shl.b32 %qh1, %qh1, 8;
    shl.b32 %qh2, %qh2, 16;
    shl.b32 %qh3, %qh3, 24;
    or.b32 %qh, %qh0, %qh1;
    or.b32 %qh, %qh, %qh2;
    or.b32 %qh, %qh, %qh3;
    shr.u32 %xh, %qh, %lane_id;
    and.b32 %xh, %xh, 1;
    shl.b32 %xh, %xh, 4;

    add.u64 %q_ptr, %blk_ptr, 8;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %qbyte, %qbyte, %shift;
    and.b32 %qbyte, %qbyte, 15;
    or.b32 %qbyte, %qbyte, %xh;
    cvt.rn.f32.u32 %qf, %qbyte;

    shl.b32 %x_idx, %blk, 5;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];

    fma.rn.f32 %term, %qf, %d, %m;
    fma.rn.f32 %acc, %term, %xv, %acc;

    add.u32 %blk, %blk, 1;
    bra L_q5_1_loop;

L_q5_1_reduce:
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

.visible .entry cipanion_matvec_q5_k(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz, %p_dmz, %p_c_loop, %p_is_lt4;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %chunk, %is, %is_m4, %is_p4, %sc_b0, %sc_b1, %sc_b2, %sc1, %m1, %sc2, %m2, %tmp_u32;
    .reg .u32 %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .u32 %qbyte, %qh_byte, %q_lo, %q_hi, %x_idx, %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %sc_ptr, %qs_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64;
    .reg .f32 %acc, %d, %dmin, %d1, %min1, %d2, %min2, %q1f, %q2f, %xl, %xh, %term, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 176;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q5k_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q5k_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 176;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u8 %d_lo, [%blk_ptr];
    ld.global.u8 %d_hi, [%blk_ptr + 1];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.lt.u32 %p_dz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %d, %d_em;
    mul.f32 %d, %d, 0f33800000;
    mov.b32 %d_lo, %d;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %d, %d_bits;

    ld.global.u8 %d_lo, [%blk_ptr + 2];
    ld.global.u8 %d_hi, [%blk_ptr + 3];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.lt.u32 %p_dmz, %d_em, 1024;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    cvt.rn.f32.u32 %dmin, %d_em;
    mul.f32 %dmin, %dmin, 0f33800000;
    mov.b32 %d_lo, %dmin;
    selp.b32 %d_bits, %d_lo, %d_bits, %p_dmz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %dmin, %d_bits;

    add.u64 %tmp64, %blk_ptr, 16;
    add.u64 %tmp64, %tmp64, %lane64;
    ld.global.u8 %qh_byte, [%tmp64];

    add.u64 %sc_ptr, %blk_ptr, 4;
    mov.u32 %chunk, 0;

L_q5k_chunk_loop:
    setp.lt.u32 %p_c_loop, %chunk, 4;
    @!%p_c_loop bra L_q5k_next_blk;

    shl.b32 %is, %chunk, 1;
    setp.lt.u32 %p_is_lt4, %is, 4;
    @%p_is_lt4 bra L_q5k_sc1_lt4;

    add.u32 %is_p4, %is, 4;
    cvt.u64.u32 %tmp64, %is_p4;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    add.u32 %is_m4, %is, -4;
    cvt.u64.u32 %tmp64, %is_m4;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b1, [%tmp64];
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b2, [%tmp64];
    and.b32 %sc1, %sc_b0, 15;
    shr.b32 %tmp_u32, %sc_b1, 6;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %sc_b0, 4;
    shr.b32 %tmp_u32, %sc_b2, 6;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %m1, %m1, %tmp_u32;
    bra L_q5k_sc1_done;

L_q5k_sc1_lt4:
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    ld.global.u8 %sc_b1, [%tmp64 + 4];
    and.b32 %sc1, %sc_b0, 63;
    and.b32 %m1, %sc_b1, 63;

L_q5k_sc1_done:
    add.u32 %is, %is, 1;
    setp.lt.u32 %p_is_lt4, %is, 4;
    @%p_is_lt4 bra L_q5k_sc2_lt4;

    add.u32 %is_p4, %is, 4;
    cvt.u64.u32 %tmp64, %is_p4;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    add.u32 %is_m4, %is, -4;
    cvt.u64.u32 %tmp64, %is_m4;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b1, [%tmp64];
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b2, [%tmp64];
    and.b32 %sc2, %sc_b0, 15;
    shr.b32 %tmp_u32, %sc_b1, 6;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %sc_b0, 4;
    shr.b32 %tmp_u32, %sc_b2, 6;
    shl.b32 %tmp_u32, %tmp_u32, 4;
    or.b32 %m2, %m2, %tmp_u32;
    bra L_q5k_sc2_done;

L_q5k_sc2_lt4:
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    ld.global.u8 %sc_b1, [%tmp64 + 4];
    and.b32 %sc2, %sc_b0, 63;
    and.b32 %m2, %sc_b1, 63;

L_q5k_sc2_done:
    cvt.rn.f32.u32 %d1, %sc1;
    mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1;
    mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2;
    mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2;
    mul.f32 %min2, %dmin, %min2;

    shl.b32 %tmp_u32, %chunk, 5;
    add.u32 %tmp_u32, %tmp_u32, 48;
    add.u32 %tmp_u32, %tmp_u32, %lane_id;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qs_ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15;
    shr.b32 %q_hi, %qbyte, 4;

    shl.b32 %tmp_u32, %chunk, 1;
    shr.u32 %sc_b0, %qh_byte, %tmp_u32;
    and.b32 %sc_b0, %sc_b0, 1;
    shl.b32 %sc_b0, %sc_b0, 4;
    or.b32 %q_lo, %q_lo, %sc_b0;

    add.u32 %tmp_u32, %tmp_u32, 1;
    shr.u32 %sc_b1, %qh_byte, %tmp_u32;
    and.b32 %sc_b1, %sc_b1, 1;
    shl.b32 %sc_b1, %sc_b1, 4;
    or.b32 %q_hi, %q_hi, %sc_b1;

    cvt.rn.f32.u32 %q1f, %q_lo;
    cvt.rn.f32.u32 %q2f, %q_hi;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp_u32, %chunk, 6;
    add.u32 %x_idx, %x_idx, %tmp_u32;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];

    mul.f32 %term, %d1, %q1f;
    sub.f32 %term, %term, %min1;
    fma.rn.f32 %acc, %xl, %term, %acc;

    mul.f32 %term, %d2, %q2f;
    sub.f32 %term, %term, %min2;
    fma.rn.f32 %acc, %xh, %term, %acc;

    add.u32 %chunk, %chunk, 1;
    bra L_q5k_chunk_loop;

L_q5k_next_blk:
    add.u32 %blk, %blk, 1;
    bra L_q5k_blk_loop;

L_q5k_reduce:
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

.visible .entry cipanion_flash_attn_f32(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_t,
    .param .u32 param_attend_len,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_q[256];
    .shared .align 4 .f32 smem_o[256];

    .reg .pred %p_oob, %p_d, %p_t, %p_norm, %p_lpos;
    .reg .u32 %h, %lane, %n_heads, %n_kv_heads, %hd, %start_t, %attend_len;
    .reg .u32 %kv_group, %kv_h, %d, %t, %pos_stride, %kv_off;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %out_base;
    .reg .u64 %sq_base, %so_base, %tmp64, %d_bytes, %h_off, %kv_bytes, %ptr;
    .reg .f32 %scale, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %qv, %kv, %vv, %ov, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_t, [param_start_t];
    ld.param.u32 %attend_len, [param_attend_len];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;

    mov.u64 %sq_base, smem_q;
    mov.u64 %so_base, smem_o;

    cvt.u64.u32 %tmp64, %h;
    cvt.u64.u32 %h_off, %hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    // Load Q[h, :] into shared SRAM and zero O[h, :] accumulator.
    mov.u32 %d, %lane;
L_fa_init:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa_init_done;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %q_base, %d_bytes;
    ld.global.f32 %qv, [%ptr];
    add.u64 %ptr, %sq_base, %d_bytes;
    st.shared.f32 [%ptr], %qv;
    add.u64 %ptr, %so_base, %d_bytes;
    st.shared.f32 [%ptr], 0f00000000;
    add.u32 %d, %d, 32;
    bra L_fa_init;

L_fa_init_done:
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %start_t;

L_fa_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fa_finalize;

    mul.lo.u32 %kv_off, %t, %pos_stride;
    mad.lo.u32 %kv_off, %kv_h, %hd, %kv_off;
    cvt.u64.u32 %kv_bytes, %kv_off;
    shl.b64 %kv_bytes, %kv_bytes, 2;

    mov.f32 %dot, 0f00000000;
    mov.u32 %d, %lane;
L_fa_dot_loop:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa_dot_reduce;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %sq_base, %d_bytes;
    ld.shared.f32 %qv, [%ptr];
    add.u64 %ptr, %k_base, %kv_bytes;
    add.u64 %ptr, %ptr, %d_bytes;
    ld.global.f32 %kv, [%ptr];
    fma.rn.f32 %dot, %qv, %kv, %dot;
    add.u32 %d, %d, 32;
    bra L_fa_dot_loop;

L_fa_dot_reduce:
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;

    // Online softmax update across all 32 lanes (identical scalar m_new, alpha, p_val).
    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    // Rescale running O[h, :] and accumulate p_val * V[t, kv_h, :] in SRAM.
    mov.u32 %d, %lane;
L_fa_acc_loop:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa_next_t;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %alpha;
    add.u64 %ptr, %v_base, %kv_bytes;
    add.u64 %ptr, %ptr, %d_bytes;
    ld.global.f32 %vv, [%ptr];
    fma.rn.f32 %ov, %p_val, %vv, %ov;
    add.u64 %ptr, %so_base, %d_bytes;
    st.shared.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fa_acc_loop;

L_fa_next_t:
    add.u32 %t, %t, 1;
    bra L_fa_t_loop;

L_fa_finalize:
    setp.gt.f32 %p_lpos, %l_i, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_i;

    mov.u32 %d, %lane;
L_fa_store:
    setp.lt.u32 %p_norm, %d, %hd;
    @!%p_norm ret;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %inv_l;
    add.u64 %ptr, %out_base, %d_bytes;
    st.global.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fa_store;
}

.visible .entry cipanion_flash_attn_nextgen_f16(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u64 param_sinks,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_k_hd,
    .param .u32 param_v_hd,
    .param .u32 param_kv_pos_stride,
    .param .u32 param_kv_head_stride,
    .param .u32 param_start_t,
    .param .u32 param_attend_len,
    .param .f32 param_scale,
    .param .f32 param_softcap
)
{
    .shared .align 4 .f32 smem_q_ng[640];
    .shared .align 4 .f32 smem_o_ng[640];

    .reg .pred %p_oob, %p_d, %p_t, %p_norm, %p_lpos, %p_cap, %p_sink;
    .reg .u32 %h, %lane, %n_heads, %n_kv_heads, %k_hd, %v_hd, %kv_pos_stride, %kv_head_stride, %start_t, %attend_len;
    .reg .u32 %kv_group, %kv_h, %d, %t, %kv_off;
    .reg .b16 %kh, %vh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %out_base, %sinks_base;
    .reg .u64 %sq_base, %so_base, %tmp64, %d_bytes, %d_bytes2, %h_off, %kv_bytes, %ptr;
    .reg .f32 %scale, %softcap, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %qv, %kv, %vv, %ov, %inv_l, %x_cap, %ex_v, %num_v, %den_v, %s_sink;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u64 %sinks_base, [param_sinks];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %k_hd, [param_k_hd];
    ld.param.u32 %v_hd, [param_v_hd];
    ld.param.u32 %kv_pos_stride, [param_kv_pos_stride];
    ld.param.u32 %kv_head_stride, [param_kv_head_stride];
    ld.param.u32 %start_t, [param_start_t];
    ld.param.u32 %attend_len, [param_attend_len];
    ld.param.f32 %scale, [param_scale];
    ld.param.f32 %softcap, [param_softcap];

    mov.u32 %h, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;

    mov.u64 %sq_base, smem_q_ng;
    mov.u64 %so_base, smem_o_ng;

    cvt.u64.u32 %tmp64, %h;
    cvt.u64.u32 %h_off, %k_hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;

    cvt.u64.u32 %h_off, %v_hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %out_base, %out_base, %h_off;

    // Load Q[h, 0..k_hd] into shared SRAM.
    mov.u32 %d, %lane;
L_fang_init_q:
    setp.lt.u32 %p_d, %d, %k_hd;
    @!%p_d bra L_fang_init_o_start;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %q_base, %d_bytes;
    ld.global.f32 %qv, [%ptr];
    add.u64 %ptr, %sq_base, %d_bytes;
    st.shared.f32 [%ptr], %qv;
    add.u32 %d, %d, 32;
    bra L_fang_init_q;

L_fang_init_o_start:
    mov.u32 %d, %lane;
L_fang_init_o:
    setp.lt.u32 %p_d, %d, %v_hd;
    @!%p_d bra L_fang_init_done;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    st.shared.f32 [%ptr], 0f00000000;
    add.u32 %d, %d, 32;
    bra L_fang_init_o;

L_fang_init_done:
    setp.gt.f32 %p_cap, %softcap, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %start_t;

L_fang_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fang_check_sink;

    mul.lo.u32 %kv_off, %t, %kv_pos_stride;
    mad.lo.u32 %kv_off, %kv_h, %kv_head_stride, %kv_off;
    cvt.u64.u32 %kv_bytes, %kv_off;
    shl.b64 %kv_bytes, %kv_bytes, 1;

    mov.f32 %dot, 0f00000000;
    mov.u32 %d, %lane;
L_fang_dot_loop:
    setp.lt.u32 %p_d, %d, %k_hd;
    @!%p_d bra L_fang_dot_reduce;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes2, %d_bytes, 1;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %sq_base, %d_bytes;
    ld.shared.f32 %qv, [%ptr];
    add.u64 %ptr, %k_base, %kv_bytes;
    add.u64 %ptr, %ptr, %d_bytes2;
    ld.global.b16 %kh, [%ptr];
    cvt.f32.f16 %kv, %kh;
    fma.rn.f32 %dot, %qv, %kv, %dot;
    add.u32 %d, %d, 32;
    bra L_fang_dot_loop;

L_fang_dot_reduce:
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    @!%p_cap bra L_fang_softmax;
    div.rn.f32 %x_cap, %score, %softcap;
    max.f32 %x_cap, %x_cap, 0fc1200000;
    min.f32 %x_cap, %x_cap, 0f41200000;
    mul.f32 %diff, %x_cap, 0f4038aa3b;
    ex2.approx.f32 %ex_v, %diff;
    sub.f32 %num_v, %ex_v, 0f3f800000;
    add.f32 %den_v, %ex_v, 0f3f800000;
    div.rn.f32 %x_cap, %num_v, %den_v;
    mul.f32 %score, %softcap, %x_cap;

L_fang_softmax:
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    mov.u32 %d, %lane;
L_fang_acc_loop:
    setp.lt.u32 %p_d, %d, %v_hd;
    @!%p_d bra L_fang_next_t;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes2, %d_bytes, 1;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %alpha;
    add.u64 %ptr, %v_base, %kv_bytes;
    add.u64 %ptr, %ptr, %d_bytes2;
    ld.global.b16 %vh, [%ptr];
    cvt.f32.f16 %vv, %vh;
    fma.rn.f32 %ov, %p_val, %vv, %ov;
    add.u64 %ptr, %so_base, %d_bytes;
    st.shared.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fang_acc_loop;

L_fang_next_t:
    add.u32 %t, %t, 1;
    bra L_fang_t_loop;

L_fang_check_sink:
    setp.ne.u64 %p_sink, %sinks_base, 0;
    @!%p_sink bra L_fang_finalize;
    cvt.u64.u32 %tmp64, %h;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sinks_base, %tmp64;
    ld.global.f32 %s_sink, [%ptr];
    max.f32 %m_new, %m_i, %s_sink;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %s_sink, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.u32 %d, %lane;
L_fang_sink_scale:
    setp.lt.u32 %p_d, %d, %v_hd;
    @!%p_d bra L_fang_finalize;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %alpha;
    st.shared.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fang_sink_scale;

L_fang_finalize:
    setp.gt.f32 %p_lpos, %l_i, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_i;

    mov.u32 %d, %lane;
L_fang_store:
    setp.lt.u32 %p_norm, %d, %v_hd;
    @!%p_norm ret;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %inv_l;
    add.u64 %ptr, %out_base, %d_bytes;
    st.global.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fang_store;
}

.visible .entry cipanion_flash_attn_f16(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_t,
    .param .u32 param_attend_len,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_q[256];
    .shared .align 4 .f32 smem_o[256];

    .reg .pred %p_oob, %p_d, %p_t, %p_norm, %p_lpos;
    .reg .u32 %h, %lane, %n_heads, %n_kv_heads, %hd, %start_t, %attend_len;
    .reg .u32 %kv_group, %kv_h, %d, %t, %pos_stride, %kv_off;
    .reg .b16 %kh, %vh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %out_base;
    .reg .u64 %sq_base, %so_base, %tmp64, %d_bytes, %d_hbytes, %h_off, %kv_bytes, %ptr;
    .reg .f32 %scale, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %qv, %kv, %vv, %ov, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_t, [param_start_t];
    ld.param.u32 %attend_len, [param_attend_len];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;

    mov.u64 %sq_base, smem_q;
    mov.u64 %so_base, smem_o;

    cvt.u64.u32 %tmp64, %h;
    cvt.u64.u32 %h_off, %hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    mov.u32 %d, %lane;
L_fa16_init:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa16_init_done;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %q_base, %d_bytes;
    ld.global.f32 %qv, [%ptr];
    add.u64 %ptr, %sq_base, %d_bytes;
    st.shared.f32 [%ptr], %qv;
    add.u64 %ptr, %so_base, %d_bytes;
    st.shared.f32 [%ptr], 0f00000000;
    add.u32 %d, %d, 32;
    bra L_fa16_init;

L_fa16_init_done:
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %start_t;

L_fa16_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fa16_finalize;

    mul.lo.u32 %kv_off, %t, %pos_stride;
    mad.lo.u32 %kv_off, %kv_h, %hd, %kv_off;
    cvt.u64.u32 %kv_bytes, %kv_off;
    shl.b64 %kv_bytes, %kv_bytes, 1;

    mov.f32 %dot, 0f00000000;
    mov.u32 %d, %lane;
L_fa16_dot_loop:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa16_dot_reduce;
    cvt.u64.u32 %d_hbytes, %d;
    shl.b64 %d_bytes, %d_hbytes, 2;
    shl.b64 %d_hbytes, %d_hbytes, 1;
    add.u64 %ptr, %sq_base, %d_bytes;
    ld.shared.f32 %qv, [%ptr];
    add.u64 %ptr, %k_base, %kv_bytes;
    add.u64 %ptr, %ptr, %d_hbytes;
    ld.global.b16 %kh, [%ptr];
    cvt.f32.f16 %kv, %kh;
    fma.rn.f32 %dot, %qv, %kv, %dot;
    add.u32 %d, %d, 32;
    bra L_fa16_dot_loop;

L_fa16_dot_reduce:
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot;
    shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    mov.u32 %d, %lane;
L_fa16_acc_loop:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa16_next_t;
    cvt.u64.u32 %d_hbytes, %d;
    shl.b64 %d_bytes, %d_hbytes, 2;
    shl.b64 %d_hbytes, %d_hbytes, 1;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %alpha;
    add.u64 %ptr, %v_base, %kv_bytes;
    add.u64 %ptr, %ptr, %d_hbytes;
    ld.global.b16 %vh, [%ptr];
    cvt.f32.f16 %vv, %vh;
    fma.rn.f32 %ov, %p_val, %vv, %ov;
    add.u64 %ptr, %so_base, %d_bytes;
    st.shared.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fa16_acc_loop;

L_fa16_next_t:
    add.u32 %t, %t, 1;
    bra L_fa16_t_loop;

L_fa16_finalize:
    setp.gt.f32 %p_lpos, %l_i, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_i;

    mov.u32 %d, %lane;
L_fa16_store:
    setp.lt.u32 %p_norm, %d, %hd;
    @!%p_norm ret;
    cvt.u64.u32 %d_bytes, %d;
    shl.b64 %d_bytes, %d_bytes, 2;
    add.u64 %ptr, %so_base, %d_bytes;
    ld.shared.f32 %ov, [%ptr];
    mul.f32 %ov, %ov, %inv_l;
    add.u64 %ptr, %out_base, %d_bytes;
    st.global.f32 [%ptr], %ov;
    add.u32 %d, %d, 32;
    bra L_fa16_store;
}

.visible .entry cipanion_rmsnorm_f32(
    .param .u64 param_out,
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u32 param_rows,
    .param .u32 param_dim,
    .param .f32 param_eps
)
{
    .shared .align 4 .f32 smem_r[8];
    .reg .pred %p_oob, %p_loop, %p_l0, %p_w0, %p_wloop;
    .reg .u32 %row, %rows, %dim, %r_tid, %warp, %lane, %i, %k;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %out_base, %x_base, %w_base, %row_off, %tmp64, %ptr, %smem_base;
    .reg .f32 %eps, %acc, %xv, %wv, %shfl_v, %inv_rms, %dim_f;

    ld.param.u64 %out_base, [param_out];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %w_base, [param_w];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %dim, [param_dim];
    ld.param.f32 %eps, [param_eps];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    cvt.u64.u32 %row_off, %row;
    cvt.u64.u32 %tmp64, %dim;
    mul.lo.u64 %row_off, %row_off, %tmp64;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %x_base, %x_base, %row_off;
    add.u64 %out_base, %out_base, %row_off;
    mov.u64 %smem_base, smem_r;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %r_tid;
L_rms_sum:
    setp.lt.u32 %p_loop, %i, %dim;
    @!%p_loop bra L_rms_wred;
    cvt.u64.u32 %tmp64, %i;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%ptr];
    fma.rn.f32 %acc, %xv, %xv, %acc;
    add.u32 %i, %i, 256;
    bra L_rms_sum;

L_rms_wred:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra L_rms_sync1;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %smem_base, %tmp64;
    st.shared.f32 [%ptr], %acc;

L_rms_sync1:
    bar.sync 0;
    setp.eq.u32 %p_w0, %r_tid, 0;
    @!%p_w0 bra L_rms_sync2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %k, 0;
L_rms_final_sum:
    setp.lt.u32 %p_wloop, %k, 8;
    @!%p_wloop bra L_rms_inv;
    cvt.u64.u32 %tmp64, %k;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %smem_base, %tmp64;
    ld.shared.f32 %xv, [%ptr];
    add.f32 %acc, %acc, %xv;
    add.u32 %k, %k, 1;
    bra L_rms_final_sum;

L_rms_inv:
    cvt.rn.f32.u32 %dim_f, %dim;
    div.rn.f32 %acc, %acc, %dim_f;
    add.f32 %acc, %acc, %eps;
    rsqrt.approx.f32 %inv_rms, %acc;
    st.shared.f32 [%smem_base], %inv_rms;

L_rms_sync2:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [%smem_base];

    mov.u32 %i, %r_tid;
L_rms_apply:
    setp.lt.u32 %p_loop, %i, %dim;
    @!%p_loop ret;
    cvt.u64.u32 %tmp64, %i;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%ptr];
    add.u64 %ptr, %w_base, %tmp64;
    ld.global.f32 %wv, [%ptr];
    mul.f32 %xv, %xv, %inv_rms;
    mul.f32 %xv, %xv, %wv;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %xv;
    add.u32 %i, %i, 256;
    bra L_rms_apply;
}

.visible .entry cipanion_rmsnorm_heads_f32(
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u32 param_total_heads,
    .param .u32 param_head_dim,
    .param .f32 param_eps
)
{
    .reg .pred %p_oob, %p_loop;
    .reg .u32 %h_idx, %total_heads, %hd, %lane, %d;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %x_base, %w_base, %h_off, %tmp64, %ptr;
    .reg .f32 %eps, %acc, %xv, %wv, %shfl_v, %inv_rms, %hd_f;

    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %w_base, [param_w];
    ld.param.u32 %total_heads, [param_total_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.f32 %eps, [param_eps];

    mov.u32 %h_idx, %ctaid.x;
    setp.ge.u32 %p_oob, %h_idx, %total_heads;
    @%p_oob ret;
    mov.u32 %lane, %tid.x;

    cvt.u64.u32 %h_off, %h_idx;
    cvt.u64.u32 %tmp64, %hd;
    mul.lo.u64 %h_off, %h_off, %tmp64;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %x_base, %x_base, %h_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %d, %lane;
L_rmsh_sum:
    setp.lt.u32 %p_loop, %d, %hd;
    @!%p_loop bra L_rmsh_red;
    cvt.u64.u32 %tmp64, %d;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%ptr];
    fma.rn.f32 %acc, %xv, %xv, %acc;
    add.u32 %d, %d, 32;
    bra L_rmsh_sum;

L_rmsh_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    cvt.rn.f32.u32 %hd_f, %hd;
    div.rn.f32 %acc, %acc, %hd_f;
    add.f32 %acc, %acc, %eps;
    rsqrt.approx.f32 %inv_rms, %acc;

    mov.u32 %d, %lane;
L_rmsh_apply:
    setp.lt.u32 %p_loop, %d, %hd;
    @!%p_loop ret;
    cvt.u64.u32 %tmp64, %d;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%ptr];
    add.u64 %ptr, %w_base, %tmp64;
    ld.global.f32 %wv, [%ptr];
    mul.f32 %xv, %xv, %inv_rms;
    mul.f32 %xv, %xv, %wv;
    add.u64 %ptr, %x_base, %tmp64;
    st.global.f32 [%ptr], %xv;
    add.u32 %d, %d, 32;
    bra L_rmsh_apply;
}

.visible .entry cipanion_rope_f32(
    .param .u64 param_x,
    .param .u32 param_rows,
    .param .u32 param_n_heads,
    .param .u32 param_head_dim,
    .param .u32 param_half_rope,
    .param .u32 param_start_pos,
    .param .f32 param_inv_freq_scale,
    .param .f32 param_inv_dim_log2_base,
    .param .u32 param_is_neox
)
{
    .reg .pred %p_oob, %p_neox;
    .reg .u32 %blk, %rows, %n_heads, %hd, %half_rope, %start_pos, %is_neox, %row, %head, %i, %pos, %idx0, %idx1;
    .reg .u64 %x_base, %h_off, %tmp64, %ptr0, %ptr1;
    .reg .f32 %inv_scale, %inv_dim_l2b, %pos_f, %i_f, %exp_v, %freq, %angle, %c, %s, %x0, %x1, %y0, %y1;

    ld.param.u64 %x_base, [param_x];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %half_rope, [param_half_rope];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.f32 %inv_scale, [param_inv_freq_scale];
    ld.param.f32 %inv_dim_l2b, [param_inv_dim_log2_base];
    ld.param.u32 %is_neox, [param_is_neox];

    mov.u32 %blk, %ctaid.x;
    mov.u32 %i, %tid.x;
    setp.ge.u32 %p_oob, %i, %half_rope;
    @%p_oob ret;

    div.u32 %row, %blk, %n_heads;
    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;
    rem.u32 %head, %blk, %n_heads;

    cvt.u64.u32 %h_off, %blk;
    cvt.u64.u32 %tmp64, %hd;
    mul.lo.u64 %h_off, %h_off, %tmp64;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %x_base, %x_base, %h_off;

    add.u32 %pos, %start_pos, %row;
    cvt.rn.f32.u32 %pos_f, %pos;
    mul.f32 %pos_f, %pos_f, %inv_scale;
    cvt.rn.f32.u32 %i_f, %i;
    mul.f32 %exp_v, %i_f, %inv_dim_l2b;
    ex2.approx.f32 %freq, %exp_v;
    mul.f32 %angle, %pos_f, %freq;
    cos.approx.f32 %c, %angle;
    sin.approx.f32 %s, %angle;

    setp.ne.u32 %p_neox, %is_neox, 0;
    @%p_neox bra L_rope_neox;
    shl.b32 %idx0, %i, 1;
    add.u32 %idx1, %idx0, 1;
    bra L_rope_apply;

L_rope_neox:
    mov.u32 %idx0, %i;
    add.u32 %idx1, %i, %half_rope;

L_rope_apply:
    cvt.u64.u32 %tmp64, %idx0;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr0, %x_base, %tmp64;
    cvt.u64.u32 %tmp64, %idx1;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr1, %x_base, %tmp64;

    ld.global.f32 %x0, [%ptr0];
    ld.global.f32 %x1, [%ptr1];
    mul.f32 %y0, %x0, %c;
    mul.f32 %y1, %x1, %s;
    sub.f32 %y0, %y0, %y1;
    mul.f32 %y1, %x0, %s;
    fma.rn.f32 %y1, %x1, %c, %y1;
    st.global.f32 [%ptr0], %y0;
    st.global.f32 [%ptr1], %y1;
    ret;
}

.visible .entry cipanion_kv_append_f16(
    .param .u64 param_k_cache,
    .param .u64 param_v_cache,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u32 param_kv_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %total, %kv_dim, %start_pos, %batch_size, %b, %d, %dst_pos;
    .reg .b16 %kh, %vh;
    .reg .u64 %kc, %vc, %ki, %vi, %in_off, %dst_off, %ptr;
    .reg .f32 %kf, %vf;

    ld.param.u64 %kc, [param_k_cache];
    ld.param.u64 %vc, [param_v_cache];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];

    mul.lo.u32 %total, %batch_size, %kv_dim;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    div.u32 %b, %idx, %kv_dim;
    rem.u32 %d, %idx, %kv_dim;
    add.u32 %dst_pos, %start_pos, %b;

    cvt.u64.u32 %in_off, %idx;
    shl.b64 %in_off, %in_off, 2;
    add.u64 %ptr, %ki, %in_off;
    ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %in_off;
    ld.global.f32 %vf, [%ptr];
    cvt.rn.f16.f32 %kh, %kf;
    cvt.rn.f16.f32 %vh, %vf;

    cvt.u64.u32 %dst_off, %dst_pos;
    cvt.u64.u32 %in_off, %kv_dim;
    mul.lo.u64 %dst_off, %dst_off, %in_off;
    cvt.u64.u32 %in_off, %d;
    add.u64 %dst_off, %dst_off, %in_off;
    shl.b64 %dst_off, %dst_off, 1;
    add.u64 %ptr, %kc, %dst_off;
    st.global.b16 [%ptr], %kh;
    add.u64 %ptr, %vc, %dst_off;
    st.global.b16 [%ptr], %vh;
    ret;
}

.visible .entry cipanion_kv_append_q8(
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u32 param_kv_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size
)
{
    // 1 warp (32 threads) per 32-element Q8_0 block (coalesced 32B int8 + 2B f16 scale).
    .reg .pred %p_oob, %p_nz, %p_l0;
    .reg .u32 %blk_idx, %lane, %kv_dim, %start_pos, %batch_size, %n_blks_pos, %total_blks;
    .reg .u32 %b, %blk_in_pos, %dst_pos, %in_elem, %dst_blk, %dst_elem;
    .reg .s32 %qki, %qvi;
    .reg .b16 %sh;
    .reg .b32 %ab_b, %shfl_b;
    .reg .u64 %kq, %ks, %vq, %vs, %ki, %vi, %off64, %ptr;
    .reg .f32 %kf, %vf, %ak, %av, %shfl_v, %sk, %sv, %inv_sk, %inv_sv, %qf;

    ld.param.u64 %kq, [param_k_q];
    ld.param.u64 %ks, [param_k_s];
    ld.param.u64 %vq, [param_v_q];
    ld.param.u64 %vs, [param_v_s];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];

    shr.u32 %n_blks_pos, %kv_dim, 5;
    mul.lo.u32 %total_blks, %batch_size, %n_blks_pos;
    mov.u32 %blk_idx, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %blk_idx, %total_blks;
    @%p_oob ret;

    div.u32 %b, %blk_idx, %n_blks_pos;
    rem.u32 %blk_in_pos, %blk_idx, %n_blks_pos;
    add.u32 %dst_pos, %start_pos, %b;

    shl.b32 %in_elem, %blk_idx, 5;
    add.u32 %in_elem, %in_elem, %lane;
    cvt.u64.u32 %off64, %in_elem;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ki, %off64; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %off64; ld.global.f32 %vf, [%ptr];

    abs.f32 %ak, %kf;
    abs.f32 %av, %vf;

    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;

    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;

    div.approx.f32 %sk, %ak, 0f42fe0000;
    setp.gt.f32 %p_nz, %ak, 0f00000000;
    mov.f32 %inv_sk, 0f00000000;
    @%p_nz div.approx.f32 %inv_sk, 0f42fe0000, %ak;

    div.approx.f32 %sv, %av, 0f42fe0000;
    setp.gt.f32 %p_nz, %av, 0f00000000;
    mov.f32 %inv_sv, 0f00000000;
    @%p_nz div.approx.f32 %inv_sv, 0f42fe0000, %av;

    mul.f32 %qf, %kf, %inv_sk;
    cvt.rni.s32.f32 %qki, %qf;
    min.s32 %qki, %qki, 127;
    max.s32 %qki, %qki, -127;

    mul.f32 %qf, %vf, %inv_sv;
    cvt.rni.s32.f32 %qvi, %qf;
    min.s32 %qvi, %qvi, 127;
    max.s32 %qvi, %qvi, -127;

    mad.lo.u32 %dst_blk, %dst_pos, %n_blks_pos, %blk_in_pos;
    shl.b32 %dst_elem, %dst_blk, 5;
    add.u32 %dst_elem, %dst_elem, %lane;
    cvt.u64.u32 %off64, %dst_elem;
    add.u64 %ptr, %kq, %off64; st.global.s8 [%ptr], %qki;
    add.u64 %ptr, %vq, %off64; st.global.s8 [%ptr], %qvi;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.u64.u32 %off64, %dst_blk;
    shl.b64 %off64, %off64, 1;
    cvt.rn.f16.f32 %sh, %sk;
    add.u64 %ptr, %ks, %off64; st.global.b16 [%ptr], %sh;
    cvt.rn.f16.f32 %sh, %sv;
    add.u64 %ptr, %vs, %off64; st.global.b16 [%ptr], %sh;
    ret;
}

.visible .entry cipanion_kv_append_f16_paged(
    .param .u64 param_k_cache,
    .param .u64 param_v_cache,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u64 param_block_table,
    .param .u32 param_kv_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %total, %kv_dim, %start_pos, %batch_size, %b, %d, %log_pos, %l_blk, %b_off, %p_blk, %dst_pos;
    .reg .b16 %kh, %vh;
    .reg .u64 %kc, %vc, %ki, %vi, %bt, %in_off, %dst_off, %bt_off, %ptr;
    .reg .f32 %kf, %vf;

    ld.param.u64 %kc, [param_k_cache];
    ld.param.u64 %vc, [param_v_cache];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u64 %bt, [param_block_table];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];

    mul.lo.u32 %total, %batch_size, %kv_dim;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    div.u32 %b, %idx, %kv_dim;
    rem.u32 %d, %idx, %kv_dim;
    add.u32 %log_pos, %start_pos, %b;
    shr.u32 %l_blk, %log_pos, 4;
    and.b32 %b_off, %log_pos, 15;
    cvt.u64.u32 %bt_off, %l_blk;
    shl.b64 %bt_off, %bt_off, 2;
    add.u64 %ptr, %bt, %bt_off;
    ld.global.u32 %p_blk, [%ptr];
    shl.b32 %dst_pos, %p_blk, 4;
    or.b32 %dst_pos, %dst_pos, %b_off;

    cvt.u64.u32 %in_off, %idx;
    shl.b64 %in_off, %in_off, 2;
    add.u64 %ptr, %ki, %in_off;
    ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %in_off;
    ld.global.f32 %vf, [%ptr];
    cvt.rn.f16.f32 %kh, %kf;
    cvt.rn.f16.f32 %vh, %vf;

    cvt.u64.u32 %dst_off, %dst_pos;
    cvt.u64.u32 %in_off, %kv_dim;
    mul.lo.u64 %dst_off, %dst_off, %in_off;
    cvt.u64.u32 %in_off, %d;
    add.u64 %dst_off, %dst_off, %in_off;
    shl.b64 %dst_off, %dst_off, 1;
    add.u64 %ptr, %kc, %dst_off;
    st.global.b16 [%ptr], %kh;
    add.u64 %ptr, %vc, %dst_off;
    st.global.b16 [%ptr], %vh;
    ret;
}

.visible .entry cipanion_kv_append_q8_paged(
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u64 param_block_table,
    .param .u32 param_kv_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size
)
{
    .reg .pred %p_oob, %p_nz, %p_l0;
    .reg .u32 %blk_idx, %lane, %kv_dim, %start_pos, %batch_size, %n_blks_pos, %total_blks;
    .reg .u32 %b, %blk_in_pos, %log_pos, %l_blk, %b_off, %p_blk, %dst_pos, %in_elem, %dst_blk, %dst_elem;
    .reg .s32 %qki, %qvi;
    .reg .b16 %sh;
    .reg .b32 %ab_b, %shfl_b;
    .reg .u64 %kq, %ks, %vq, %vs, %ki, %vi, %bt, %bt_off, %off64, %ptr;
    .reg .f32 %kf, %vf, %ak, %av, %shfl_v, %sk, %sv, %inv_sk, %inv_sv, %qf;

    ld.param.u64 %kq, [param_k_q];
    ld.param.u64 %ks, [param_k_s];
    ld.param.u64 %vq, [param_v_q];
    ld.param.u64 %vs, [param_v_s];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u64 %bt, [param_block_table];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];

    shr.u32 %n_blks_pos, %kv_dim, 5;
    mul.lo.u32 %total_blks, %batch_size, %n_blks_pos;
    mov.u32 %blk_idx, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %blk_idx, %total_blks;
    @%p_oob ret;

    div.u32 %b, %blk_idx, %n_blks_pos;
    rem.u32 %blk_in_pos, %blk_idx, %n_blks_pos;
    add.u32 %log_pos, %start_pos, %b;
    shr.u32 %l_blk, %log_pos, 4;
    and.b32 %b_off, %log_pos, 15;
    cvt.u64.u32 %bt_off, %l_blk;
    shl.b64 %bt_off, %bt_off, 2;
    add.u64 %ptr, %bt, %bt_off;
    ld.global.u32 %p_blk, [%ptr];
    shl.b32 %dst_pos, %p_blk, 4;
    or.b32 %dst_pos, %dst_pos, %b_off;

    shl.b32 %in_elem, %blk_idx, 5;
    add.u32 %in_elem, %in_elem, %lane;
    cvt.u64.u32 %off64, %in_elem;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ki, %off64; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %off64; ld.global.f32 %vf, [%ptr];

    abs.f32 %ak, %kf;
    abs.f32 %av, %vf;

    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;

    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;

    div.approx.f32 %sk, %ak, 0f42fe0000;
    setp.gt.f32 %p_nz, %ak, 0f00000000;
    mov.f32 %inv_sk, 0f00000000;
    @%p_nz div.approx.f32 %inv_sk, 0f42fe0000, %ak;

    div.approx.f32 %sv, %av, 0f42fe0000;
    setp.gt.f32 %p_nz, %av, 0f00000000;
    mov.f32 %inv_sv, 0f00000000;
    @%p_nz div.approx.f32 %inv_sv, 0f42fe0000, %av;

    mul.f32 %qf, %kf, %inv_sk;
    cvt.rni.s32.f32 %qki, %qf;
    min.s32 %qki, %qki, 127;
    max.s32 %qki, %qki, -127;

    mul.f32 %qf, %vf, %inv_sv;
    cvt.rni.s32.f32 %qvi, %qf;
    min.s32 %qvi, %qvi, 127;
    max.s32 %qvi, %qvi, -127;

    mad.lo.u32 %dst_blk, %dst_pos, %n_blks_pos, %blk_in_pos;
    shl.b32 %dst_elem, %dst_blk, 5;
    add.u32 %dst_elem, %dst_elem, %lane;
    cvt.u64.u32 %off64, %dst_elem;
    add.u64 %ptr, %kq, %off64; st.global.s8 [%ptr], %qki;
    add.u64 %ptr, %vq, %off64; st.global.s8 [%ptr], %qvi;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.u64.u32 %off64, %dst_blk;
    shl.b64 %off64, %off64, 1;
    cvt.rn.f16.f32 %sh, %sk;
    add.u64 %ptr, %ks, %off64; st.global.b16 [%ptr], %sh;
    cvt.rn.f16.f32 %sh, %sv;
    add.u64 %ptr, %vs, %off64; st.global.b16 [%ptr], %sh;
    ret;
}

.visible .entry cipanion_flash_attn_q8_batch(
    .param .u64 param_q,
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .f32 param_scale
)
{
    // 8-warp (256-thread) Split-T Online-Softmax FlashAttention directly over GPU-resident Q8_0 KV-Cache.
    // Cuts KV-cache VRAM footprint by ~47% and halves KV memory bandwidth on long contexts.
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_l[8];
    .shared .align 4 .f32 smem_o[2048];

    .reg .pred %p_oob, %p_t, %p_hi, %p_l0, %p_lpos, %p_wloop, %p_wpos;
    .reg .pred %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %h, %b, %r_tid, %warp, %lane, %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %attend_len;
    .reg .u32 %kv_group, %kv_h, %t, %pos_stride, %kv_base_h, %kv_off, %kv_blk_off, %qh_idx, %d, %w, %wo_idx;
    .reg .s32 %qi;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %out_base, %sm_base, %sl_base, %so_base;
    .reg .u64 %tmp64, %h_off, %kv_q_off, %kv_s_off, %kq_ptr, %ks_ptr, %vq_ptr, %vs_ptr, %ptr, %lane_b, %lane_fbytes;
    .reg .f32 %scale, %sc, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;
    .reg .f32 %kv, %vv, %m_max, %l_tot, %o_tot, %mw, %lw, %sw, %ow, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %kq_base, [param_k_q];
    ld.param.u64 %ks_base, [param_k_s];
    ld.param.u64 %vq_base, [param_v_q];
    ld.param.u64 %vs_base, [param_v_s];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch_size;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    add.u32 %attend_len, %start_pos, %b;
    add.u32 %attend_len, %attend_len, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_base, smem_m;
    mov.u64 %sl_base, smem_l;
    mov.u64 %so_base, smem_o;

    mad.lo.u32 %qh_idx, %b, %n_heads, %h;
    cvt.u64.u32 %tmp64, %qh_idx;
    cvt.u64.u32 %h_off, %hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    cvt.u64.u32 %lane_b, %lane;
    shl.b64 %lane_fbytes, %lane_b, 2;
    add.u64 %ptr, %q_base, %lane_fbytes;

    setp.gt.u32 %p_hi, %hd, 128;
    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.f32 %q4, 0f00000000; mov.f32 %q5, 0f00000000; mov.f32 %q6, 0f00000000; mov.f32 %q7, 0f00000000;
    @%p_d0 ld.global.f32 %q0, [%ptr];
    @%p_d1 ld.global.f32 %q1, [%ptr + 128];
    @%p_d2 ld.global.f32 %q2, [%ptr + 256];
    @%p_d3 ld.global.f32 %q3, [%ptr + 384];
    @%p_d4 ld.global.f32 %q4, [%ptr + 512];
    @%p_d5 ld.global.f32 %q5, [%ptr + 640];
    @%p_d6 ld.global.f32 %q6, [%ptr + 768];
    @%p_d7 ld.global.f32 %q7, [%ptr + 896];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_faq8_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_faq8_merge_store;

    mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    cvt.u64.u32 %kv_q_off, %kv_off;
    shr.u32 %kv_blk_off, %kv_off, 5;
    cvt.u64.u32 %kv_s_off, %kv_blk_off;
    shl.b64 %kv_s_off, %kv_s_off, 1;

    add.u64 %kq_ptr, %kq_base, %kv_q_off;
    add.u64 %kq_ptr, %kq_ptr, %lane_b;
    add.u64 %ks_ptr, %ks_base, %kv_s_off;

    mov.f32 %dot, 0f00000000;
    @%p_d0 ld.global.b16 %sh, [%ks_ptr];      @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.s8 %qi, [%kq_ptr];       @%p_d0 cvt.rn.f32.s32 %kv, %qi; @%p_d0 mul.f32 %kv, %kv, %sc; @%p_d0 fma.rn.f32 %dot, %q0, %kv, %dot;
    @%p_d1 ld.global.b16 %sh, [%ks_ptr + 2];  @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.s8 %qi, [%kq_ptr + 32];  @%p_d1 cvt.rn.f32.s32 %kv, %qi; @%p_d1 mul.f32 %kv, %kv, %sc; @%p_d1 fma.rn.f32 %dot, %q1, %kv, %dot;
    @%p_d2 ld.global.b16 %sh, [%ks_ptr + 4];  @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.s8 %qi, [%kq_ptr + 64];  @%p_d2 cvt.rn.f32.s32 %kv, %qi; @%p_d2 mul.f32 %kv, %kv, %sc; @%p_d2 fma.rn.f32 %dot, %q2, %kv, %dot;
    @%p_d3 ld.global.b16 %sh, [%ks_ptr + 6];  @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.s8 %qi, [%kq_ptr + 96];  @%p_d3 cvt.rn.f32.s32 %kv, %qi; @%p_d3 mul.f32 %kv, %kv, %sc; @%p_d3 fma.rn.f32 %dot, %q3, %kv, %dot;
    @!%p_hi bra L_faq8_dot_reduce;
    @%p_d4 ld.global.b16 %sh, [%ks_ptr + 8];  @%p_d4 cvt.f32.f16 %sc, %sh; @%p_d4 ld.global.s8 %qi, [%kq_ptr + 128]; @%p_d4 cvt.rn.f32.s32 %kv, %qi; @%p_d4 mul.f32 %kv, %kv, %sc; @%p_d4 fma.rn.f32 %dot, %q4, %kv, %dot;
    @%p_d5 ld.global.b16 %sh, [%ks_ptr + 10]; @%p_d5 cvt.f32.f16 %sc, %sh; @%p_d5 ld.global.s8 %qi, [%kq_ptr + 160]; @%p_d5 cvt.rn.f32.s32 %kv, %qi; @%p_d5 mul.f32 %kv, %kv, %sc; @%p_d5 fma.rn.f32 %dot, %q5, %kv, %dot;
    @%p_d6 ld.global.b16 %sh, [%ks_ptr + 12]; @%p_d6 cvt.f32.f16 %sc, %sh; @%p_d6 ld.global.s8 %qi, [%kq_ptr + 192]; @%p_d6 cvt.rn.f32.s32 %kv, %qi; @%p_d6 mul.f32 %kv, %kv, %sc; @%p_d6 fma.rn.f32 %dot, %q6, %kv, %dot;
    @%p_d7 ld.global.b16 %sh, [%ks_ptr + 14]; @%p_d7 cvt.f32.f16 %sc, %sh; @%p_d7 ld.global.s8 %qi, [%kq_ptr + 224]; @%p_d7 cvt.rn.f32.s32 %kv, %qi; @%p_d7 mul.f32 %kv, %kv, %sc; @%p_d7 fma.rn.f32 %dot, %q7, %kv, %dot;

L_faq8_dot_reduce:
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    add.u64 %vq_ptr, %vq_base, %kv_q_off;
    add.u64 %vq_ptr, %vq_ptr, %lane_b;
    add.u64 %vs_ptr, %vs_base, %kv_s_off;

    @%p_d0 mul.f32 %o0, %o0, %alpha; @%p_d0 ld.global.b16 %sh, [%vs_ptr];      @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.s8 %qi, [%vq_ptr];       @%p_d0 cvt.rn.f32.s32 %vv, %qi; @%p_d0 mul.f32 %vv, %vv, %sc; @%p_d0 fma.rn.f32 %o0, %p_val, %vv, %o0;
    @%p_d1 mul.f32 %o1, %o1, %alpha; @%p_d1 ld.global.b16 %sh, [%vs_ptr + 2];  @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.s8 %qi, [%vq_ptr + 32];  @%p_d1 cvt.rn.f32.s32 %vv, %qi; @%p_d1 mul.f32 %vv, %vv, %sc; @%p_d1 fma.rn.f32 %o1, %p_val, %vv, %o1;
    @%p_d2 mul.f32 %o2, %o2, %alpha; @%p_d2 ld.global.b16 %sh, [%vs_ptr + 4];  @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.s8 %qi, [%vq_ptr + 64];  @%p_d2 cvt.rn.f32.s32 %vv, %qi; @%p_d2 mul.f32 %vv, %vv, %sc; @%p_d2 fma.rn.f32 %o2, %p_val, %vv, %o2;
    @%p_d3 mul.f32 %o3, %o3, %alpha; @%p_d3 ld.global.b16 %sh, [%vs_ptr + 6];  @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.s8 %qi, [%vq_ptr + 96];  @%p_d3 cvt.rn.f32.s32 %vv, %qi; @%p_d3 mul.f32 %vv, %vv, %sc; @%p_d3 fma.rn.f32 %o3, %p_val, %vv, %o3;
    @!%p_hi bra L_faq8_next_t;
    @%p_d4 mul.f32 %o4, %o4, %alpha; @%p_d4 ld.global.b16 %sh, [%vs_ptr + 8];  @%p_d4 cvt.f32.f16 %sc, %sh; @%p_d4 ld.global.s8 %qi, [%vq_ptr + 128]; @%p_d4 cvt.rn.f32.s32 %vv, %qi; @%p_d4 mul.f32 %vv, %vv, %sc; @%p_d4 fma.rn.f32 %o4, %p_val, %vv, %o4;
    @%p_d5 mul.f32 %o5, %o5, %alpha; @%p_d5 ld.global.b16 %sh, [%vs_ptr + 10]; @%p_d5 cvt.f32.f16 %sc, %sh; @%p_d5 ld.global.s8 %qi, [%vq_ptr + 160]; @%p_d5 cvt.rn.f32.s32 %vv, %qi; @%p_d5 mul.f32 %vv, %vv, %sc; @%p_d5 fma.rn.f32 %o5, %p_val, %vv, %o5;
    @%p_d6 mul.f32 %o6, %o6, %alpha; @%p_d6 ld.global.b16 %sh, [%vs_ptr + 12]; @%p_d6 cvt.f32.f16 %sc, %sh; @%p_d6 ld.global.s8 %qi, [%vq_ptr + 192]; @%p_d6 cvt.rn.f32.s32 %vv, %qi; @%p_d6 mul.f32 %vv, %vv, %sc; @%p_d6 fma.rn.f32 %o6, %p_val, %vv, %o6;
    @%p_d7 mul.f32 %o7, %o7, %alpha; @%p_d7 ld.global.b16 %sh, [%vs_ptr + 14]; @%p_d7 cvt.f32.f16 %sc, %sh; @%p_d7 ld.global.s8 %qi, [%vq_ptr + 224]; @%p_d7 cvt.rn.f32.s32 %vv, %qi; @%p_d7 mul.f32 %vv, %vv, %sc; @%p_d7 fma.rn.f32 %o7, %p_val, %vv, %o7;

L_faq8_next_t:
    add.u32 %t, %t, 8;
    bra L_faq8_t_loop;

L_faq8_merge_store:
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra L_faq8_store_o;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_base, %tmp64; st.shared.f32 [%ptr], %m_i;
    add.u64 %ptr, %sl_base, %tmp64; st.shared.f32 [%ptr], %l_i;

L_faq8_store_o:
    shl.b32 %wo_idx, %warp, 8;
    add.u32 %wo_idx, %wo_idx, %lane;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64;
    @%p_d0 st.shared.f32 [%ptr], %o0;
    @%p_d1 st.shared.f32 [%ptr + 128], %o1;
    @%p_d2 st.shared.f32 [%ptr + 256], %o2;
    @%p_d3 st.shared.f32 [%ptr + 384], %o3;
    @%p_d4 st.shared.f32 [%ptr + 512], %o4;
    @%p_d5 st.shared.f32 [%ptr + 640], %o5;
    @%p_d6 st.shared.f32 [%ptr + 768], %o6;
    @%p_d7 st.shared.f32 [%ptr + 896], %o7;

    bar.sync 0;

    setp.ge.u32 %p_oob, %r_tid, %hd;
    @%p_oob ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_faq8_mmax:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_faq8_combine;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_faq8_mmax;

L_faq8_combine:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %o_tot, 0f00000000;
    mov.u32 %w, 0;
L_faq8_cloop:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_faq8_finalize;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_faq8_cnext;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %wo_idx, %w, 8;
    add.u32 %wo_idx, %wo_idx, %r_tid;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64; ld.shared.f32 %ow, [%ptr];
    fma.rn.f32 %o_tot, %ow, %sw, %o_tot;
L_faq8_cnext:
    add.u32 %w, %w, 1;
    bra L_faq8_cloop;

L_faq8_finalize:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %o_tot, %o_tot, %inv_l;
    cvt.u64.u32 %tmp64, %r_tid;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %o_tot;
    ret;
}

.visible .entry cipanion_flash_attn_f16_batch(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .f32 param_scale
)
{
    // 8-warp (256-thread) Split-T Parallel Online-Softmax FlashAttention with register Q/O accumulators.
    // Eliminates warp underutilization and shared-memory churn on long KV-cache decode contexts.
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_l[8];
    .shared .align 4 .f32 smem_o[2048];

    .reg .pred %p_oob, %p_t, %p_hi, %p_l0, %p_lpos, %p_wloop, %p_wpos;
    .reg .pred %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %h, %b, %r_tid, %warp, %lane, %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %attend_len;
    .reg .u32 %kv_group, %kv_h, %t, %pos_stride, %kv_base_h, %kv_off, %qh_idx, %d, %w, %wo_idx;
    .reg .b16 %kh, %vh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %out_base, %sm_base, %sl_base, %so_base;
    .reg .u64 %tmp64, %h_off, %kv_bytes, %k_ptr, %v_ptr, %ptr, %lane_hbytes, %lane_fbytes;
    .reg .f32 %scale, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;
    .reg .f32 %kv, %vv, %m_max, %l_tot, %o_tot, %mw, %lw, %sw, %ow, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch_size;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    add.u32 %attend_len, %start_pos, %b;
    add.u32 %attend_len, %attend_len, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_base, smem_m;
    mov.u64 %sl_base, smem_l;
    mov.u64 %so_base, smem_o;

    mad.lo.u32 %qh_idx, %b, %n_heads, %h;
    cvt.u64.u32 %tmp64, %qh_idx;
    cvt.u64.u32 %h_off, %hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    // Precompute per-lane dimension predicates and preload Q into registers.
    cvt.u64.u32 %lane_hbytes, %lane;
    shl.b64 %lane_fbytes, %lane_hbytes, 2;
    shl.b64 %lane_hbytes, %lane_hbytes, 1;
    add.u64 %ptr, %q_base, %lane_fbytes;

    setp.gt.u32 %p_hi, %hd, 128;
    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.f32 %q4, 0f00000000; mov.f32 %q5, 0f00000000; mov.f32 %q6, 0f00000000; mov.f32 %q7, 0f00000000;
    @%p_d0 ld.global.f32 %q0, [%ptr];
    @%p_d1 ld.global.f32 %q1, [%ptr + 128];
    @%p_d2 ld.global.f32 %q2, [%ptr + 256];
    @%p_d3 ld.global.f32 %q3, [%ptr + 384];
    @%p_d4 ld.global.f32 %q4, [%ptr + 512];
    @%p_d5 ld.global.f32 %q5, [%ptr + 640];
    @%p_d6 ld.global.f32 %q6, [%ptr + 768];
    @%p_d7 ld.global.f32 %q7, [%ptr + 896];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_fab_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fab_merge_store;

    mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    cvt.u64.u32 %kv_bytes, %kv_off;
    shl.b64 %kv_bytes, %kv_bytes, 1;
    add.u64 %k_ptr, %k_base, %kv_bytes;
    add.u64 %k_ptr, %k_ptr, %lane_hbytes;

    mov.f32 %dot, 0f00000000;
    @%p_d0 ld.global.b16 %kh, [%k_ptr];       @%p_d0 cvt.f32.f16 %kv, %kh; @%p_d0 fma.rn.f32 %dot, %q0, %kv, %dot;
    @%p_d1 ld.global.b16 %kh, [%k_ptr + 64];  @%p_d1 cvt.f32.f16 %kv, %kh; @%p_d1 fma.rn.f32 %dot, %q1, %kv, %dot;
    @%p_d2 ld.global.b16 %kh, [%k_ptr + 128]; @%p_d2 cvt.f32.f16 %kv, %kh; @%p_d2 fma.rn.f32 %dot, %q2, %kv, %dot;
    @%p_d3 ld.global.b16 %kh, [%k_ptr + 192]; @%p_d3 cvt.f32.f16 %kv, %kh; @%p_d3 fma.rn.f32 %dot, %q3, %kv, %dot;
    @!%p_hi bra L_fab_dot_reduce;
    @%p_d4 ld.global.b16 %kh, [%k_ptr + 256]; @%p_d4 cvt.f32.f16 %kv, %kh; @%p_d4 fma.rn.f32 %dot, %q4, %kv, %dot;
    @%p_d5 ld.global.b16 %kh, [%k_ptr + 320]; @%p_d5 cvt.f32.f16 %kv, %kh; @%p_d5 fma.rn.f32 %dot, %q5, %kv, %dot;
    @%p_d6 ld.global.b16 %kh, [%k_ptr + 384]; @%p_d6 cvt.f32.f16 %kv, %kh; @%p_d6 fma.rn.f32 %dot, %q6, %kv, %dot;
    @%p_d7 ld.global.b16 %kh, [%k_ptr + 448]; @%p_d7 cvt.f32.f16 %kv, %kh; @%p_d7 fma.rn.f32 %dot, %q7, %kv, %dot;

L_fab_dot_reduce:
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    add.u64 %v_ptr, %v_base, %kv_bytes;
    add.u64 %v_ptr, %v_ptr, %lane_hbytes;

    @%p_d0 mul.f32 %o0, %o0, %alpha; @%p_d0 ld.global.b16 %vh, [%v_ptr];       @%p_d0 cvt.f32.f16 %vv, %vh; @%p_d0 fma.rn.f32 %o0, %p_val, %vv, %o0;
    @%p_d1 mul.f32 %o1, %o1, %alpha; @%p_d1 ld.global.b16 %vh, [%v_ptr + 64];  @%p_d1 cvt.f32.f16 %vv, %vh; @%p_d1 fma.rn.f32 %o1, %p_val, %vv, %o1;
    @%p_d2 mul.f32 %o2, %o2, %alpha; @%p_d2 ld.global.b16 %vh, [%v_ptr + 128]; @%p_d2 cvt.f32.f16 %vv, %vh; @%p_d2 fma.rn.f32 %o2, %p_val, %vv, %o2;
    @%p_d3 mul.f32 %o3, %o3, %alpha; @%p_d3 ld.global.b16 %vh, [%v_ptr + 192]; @%p_d3 cvt.f32.f16 %vv, %vh; @%p_d3 fma.rn.f32 %o3, %p_val, %vv, %o3;
    @!%p_hi bra L_fab_next_t;
    @%p_d4 mul.f32 %o4, %o4, %alpha; @%p_d4 ld.global.b16 %vh, [%v_ptr + 256]; @%p_d4 cvt.f32.f16 %vv, %vh; @%p_d4 fma.rn.f32 %o4, %p_val, %vv, %o4;
    @%p_d5 mul.f32 %o5, %o5, %alpha; @%p_d5 ld.global.b16 %vh, [%v_ptr + 320]; @%p_d5 cvt.f32.f16 %vv, %vh; @%p_d5 fma.rn.f32 %o5, %p_val, %vv, %o5;
    @%p_d6 mul.f32 %o6, %o6, %alpha; @%p_d6 ld.global.b16 %vh, [%v_ptr + 384]; @%p_d6 cvt.f32.f16 %vv, %vh; @%p_d6 fma.rn.f32 %o6, %p_val, %vv, %o6;
    @%p_d7 mul.f32 %o7, %o7, %alpha; @%p_d7 ld.global.b16 %vh, [%v_ptr + 448]; @%p_d7 cvt.f32.f16 %vv, %vh; @%p_d7 fma.rn.f32 %o7, %p_val, %vv, %o7;

L_fab_next_t:
    add.u32 %t, %t, 8;
    bra L_fab_t_loop;

L_fab_merge_store:
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra L_fab_store_o;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_base, %tmp64; st.shared.f32 [%ptr], %m_i;
    add.u64 %ptr, %sl_base, %tmp64; st.shared.f32 [%ptr], %l_i;

L_fab_store_o:
    shl.b32 %wo_idx, %warp, 8;
    add.u32 %wo_idx, %wo_idx, %lane;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64;
    @%p_d0 st.shared.f32 [%ptr], %o0;
    @%p_d1 st.shared.f32 [%ptr + 128], %o1;
    @%p_d2 st.shared.f32 [%ptr + 256], %o2;
    @%p_d3 st.shared.f32 [%ptr + 384], %o3;
    @%p_d4 st.shared.f32 [%ptr + 512], %o4;
    @%p_d5 st.shared.f32 [%ptr + 640], %o5;
    @%p_d6 st.shared.f32 [%ptr + 768], %o6;
    @%p_d7 st.shared.f32 [%ptr + 896], %o7;

    bar.sync 0;

    setp.ge.u32 %p_oob, %r_tid, %hd;
    @%p_oob ret;

    // Cross-warp exact Online-Softmax merge (1 thread per output dimension d = r_tid).
    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_fab_mmax:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fab_combine;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_fab_mmax;

L_fab_combine:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %o_tot, 0f00000000;
    mov.u32 %w, 0;
L_fab_cloop:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fab_finalize;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_fab_cnext;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %wo_idx, %w, 8;
    add.u32 %wo_idx, %wo_idx, %r_tid;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64; ld.shared.f32 %ow, [%ptr];
    fma.rn.f32 %o_tot, %ow, %sw, %o_tot;
L_fab_cnext:
    add.u32 %w, %w, 1;
    bra L_fab_cloop;

L_fab_finalize:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %o_tot, %o_tot, %inv_l;
    cvt.u64.u32 %tmp64, %r_tid;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %o_tot;
    ret;
}

.visible .entry cipanion_flash_attn_q8_paged(
    .param .u64 param_q,
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_out,
    .param .u64 param_block_table,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_l[8];
    .shared .align 4 .f32 smem_o[2048];

    .reg .pred %p_oob, %p_t, %p_hi, %p_l0, %p_lpos, %p_wloop, %p_wpos;
    .reg .pred %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %h, %b, %r_tid, %warp, %lane, %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %attend_len;
    .reg .u32 %kv_group, %kv_h, %t, %l_blk, %b_off, %p_blk, %phys_t, %pos_stride, %kv_base_h, %kv_off, %kv_blk_off, %qh_idx, %d, %w, %wo_idx;
    .reg .s32 %qi;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %out_base, %bt_base, %bt_off, %bt_ptr, %sm_base, %sl_base, %so_base;
    .reg .u64 %tmp64, %h_off, %kv_q_off, %kv_s_off, %kq_ptr, %ks_ptr, %vq_ptr, %vs_ptr, %ptr, %lane_b, %lane_fbytes;
    .reg .f32 %scale, %sc, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;
    .reg .f32 %kv, %vv, %m_max, %l_tot, %o_tot, %mw, %lw, %sw, %ow, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %kq_base, [param_k_q];
    ld.param.u64 %ks_base, [param_k_s];
    ld.param.u64 %vq_base, [param_v_q];
    ld.param.u64 %vs_base, [param_v_s];
    ld.param.u64 %out_base, [param_out];
    ld.param.u64 %bt_base, [param_block_table];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch_size;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    add.u32 %attend_len, %start_pos, %b;
    add.u32 %attend_len, %attend_len, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_base, smem_m;
    mov.u64 %sl_base, smem_l;
    mov.u64 %so_base, smem_o;

    mad.lo.u32 %qh_idx, %b, %n_heads, %h;
    cvt.u64.u32 %tmp64, %qh_idx;
    cvt.u64.u32 %h_off, %hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    cvt.u64.u32 %lane_b, %lane;
    shl.b64 %lane_fbytes, %lane_b, 2;
    add.u64 %ptr, %q_base, %lane_fbytes;

    setp.gt.u32 %p_hi, %hd, 128;
    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.f32 %q4, 0f00000000; mov.f32 %q5, 0f00000000; mov.f32 %q6, 0f00000000; mov.f32 %q7, 0f00000000;
    @%p_d0 ld.global.f32 %q0, [%ptr];
    @%p_d1 ld.global.f32 %q1, [%ptr + 128];
    @%p_d2 ld.global.f32 %q2, [%ptr + 256];
    @%p_d3 ld.global.f32 %q3, [%ptr + 384];
    @%p_d4 ld.global.f32 %q4, [%ptr + 512];
    @%p_d5 ld.global.f32 %q5, [%ptr + 640];
    @%p_d6 ld.global.f32 %q6, [%ptr + 768];
    @%p_d7 ld.global.f32 %q7, [%ptr + 896];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_fapq8_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fapq8_merge_store;

    shr.u32 %l_blk, %t, 4;
    and.b32 %b_off, %t, 15;
    cvt.u64.u32 %bt_off, %l_blk;
    shl.b64 %bt_off, %bt_off, 2;
    add.u64 %bt_ptr, %bt_base, %bt_off;
    ld.global.u32 %p_blk, [%bt_ptr];
    shl.b32 %phys_t, %p_blk, 4;
    or.b32 %phys_t, %phys_t, %b_off;

    mad.lo.u32 %kv_off, %phys_t, %pos_stride, %kv_base_h;
    cvt.u64.u32 %kv_q_off, %kv_off;
    shr.u32 %kv_blk_off, %kv_off, 5;
    cvt.u64.u32 %kv_s_off, %kv_blk_off;
    shl.b64 %kv_s_off, %kv_s_off, 1;

    add.u64 %kq_ptr, %kq_base, %kv_q_off;
    add.u64 %kq_ptr, %kq_ptr, %lane_b;
    add.u64 %ks_ptr, %ks_base, %kv_s_off;

    mov.f32 %dot, 0f00000000;
    @%p_d0 ld.global.b16 %sh, [%ks_ptr];      @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.s8 %qi, [%kq_ptr];       @%p_d0 cvt.rn.f32.s32 %kv, %qi; @%p_d0 mul.f32 %kv, %kv, %sc; @%p_d0 fma.rn.f32 %dot, %q0, %kv, %dot;
    @%p_d1 ld.global.b16 %sh, [%ks_ptr + 2];  @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.s8 %qi, [%kq_ptr + 32];  @%p_d1 cvt.rn.f32.s32 %kv, %qi; @%p_d1 mul.f32 %kv, %kv, %sc; @%p_d1 fma.rn.f32 %dot, %q1, %kv, %dot;
    @%p_d2 ld.global.b16 %sh, [%ks_ptr + 4];  @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.s8 %qi, [%kq_ptr + 64];  @%p_d2 cvt.rn.f32.s32 %kv, %qi; @%p_d2 mul.f32 %kv, %kv, %sc; @%p_d2 fma.rn.f32 %dot, %q2, %kv, %dot;
    @%p_d3 ld.global.b16 %sh, [%ks_ptr + 6];  @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.s8 %qi, [%kq_ptr + 96];  @%p_d3 cvt.rn.f32.s32 %kv, %qi; @%p_d3 mul.f32 %kv, %kv, %sc; @%p_d3 fma.rn.f32 %dot, %q3, %kv, %dot;
    @!%p_hi bra L_fapq8_dot_reduce;
    @%p_d4 ld.global.b16 %sh, [%ks_ptr + 8];  @%p_d4 cvt.f32.f16 %sc, %sh; @%p_d4 ld.global.s8 %qi, [%kq_ptr + 128]; @%p_d4 cvt.rn.f32.s32 %kv, %qi; @%p_d4 mul.f32 %kv, %kv, %sc; @%p_d4 fma.rn.f32 %dot, %q4, %kv, %dot;
    @%p_d5 ld.global.b16 %sh, [%ks_ptr + 10]; @%p_d5 cvt.f32.f16 %sc, %sh; @%p_d5 ld.global.s8 %qi, [%kq_ptr + 160]; @%p_d5 cvt.rn.f32.s32 %kv, %qi; @%p_d5 mul.f32 %kv, %kv, %sc; @%p_d5 fma.rn.f32 %dot, %q5, %kv, %dot;
    @%p_d6 ld.global.b16 %sh, [%ks_ptr + 12]; @%p_d6 cvt.f32.f16 %sc, %sh; @%p_d6 ld.global.s8 %qi, [%kq_ptr + 192]; @%p_d6 cvt.rn.f32.s32 %kv, %qi; @%p_d6 mul.f32 %kv, %kv, %sc; @%p_d6 fma.rn.f32 %dot, %q6, %kv, %dot;
    @%p_d7 ld.global.b16 %sh, [%ks_ptr + 14]; @%p_d7 cvt.f32.f16 %sc, %sh; @%p_d7 ld.global.s8 %qi, [%kq_ptr + 224]; @%p_d7 cvt.rn.f32.s32 %kv, %qi; @%p_d7 mul.f32 %kv, %kv, %sc; @%p_d7 fma.rn.f32 %dot, %q7, %kv, %dot;

L_fapq8_dot_reduce:
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    add.u64 %vq_ptr, %vq_base, %kv_q_off;
    add.u64 %vq_ptr, %vq_ptr, %lane_b;
    add.u64 %vs_ptr, %vs_base, %kv_s_off;

    @%p_d0 mul.f32 %o0, %o0, %alpha; @%p_d0 ld.global.b16 %sh, [%vs_ptr];      @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.s8 %qi, [%vq_ptr];       @%p_d0 cvt.rn.f32.s32 %vv, %qi; @%p_d0 mul.f32 %vv, %vv, %sc; @%p_d0 fma.rn.f32 %o0, %p_val, %vv, %o0;
    @%p_d1 mul.f32 %o1, %o1, %alpha; @%p_d1 ld.global.b16 %sh, [%vs_ptr + 2];  @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.s8 %qi, [%vq_ptr + 32];  @%p_d1 cvt.rn.f32.s32 %vv, %qi; @%p_d1 mul.f32 %vv, %vv, %sc; @%p_d1 fma.rn.f32 %o1, %p_val, %vv, %o1;
    @%p_d2 mul.f32 %o2, %o2, %alpha; @%p_d2 ld.global.b16 %sh, [%vs_ptr + 4];  @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.s8 %qi, [%vq_ptr + 64];  @%p_d2 cvt.rn.f32.s32 %vv, %qi; @%p_d2 mul.f32 %vv, %vv, %sc; @%p_d2 fma.rn.f32 %o2, %p_val, %vv, %o2;
    @%p_d3 mul.f32 %o3, %o3, %alpha; @%p_d3 ld.global.b16 %sh, [%vs_ptr + 6];  @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.s8 %qi, [%vq_ptr + 96];  @%p_d3 cvt.rn.f32.s32 %vv, %qi; @%p_d3 mul.f32 %vv, %vv, %sc; @%p_d3 fma.rn.f32 %o3, %p_val, %vv, %o3;
    @!%p_hi bra L_fapq8_next_t;
    @%p_d4 mul.f32 %o4, %o4, %alpha; @%p_d4 ld.global.b16 %sh, [%vs_ptr + 8];  @%p_d4 cvt.f32.f16 %sc, %sh; @%p_d4 ld.global.s8 %qi, [%vq_ptr + 128]; @%p_d4 cvt.rn.f32.s32 %vv, %qi; @%p_d4 mul.f32 %vv, %vv, %sc; @%p_d4 fma.rn.f32 %o4, %p_val, %vv, %o4;
    @%p_d5 mul.f32 %o5, %o5, %alpha; @%p_d5 ld.global.b16 %sh, [%vs_ptr + 10]; @%p_d5 cvt.f32.f16 %sc, %sh; @%p_d5 ld.global.s8 %qi, [%vq_ptr + 160]; @%p_d5 cvt.rn.f32.s32 %vv, %qi; @%p_d5 mul.f32 %vv, %vv, %sc; @%p_d5 fma.rn.f32 %o5, %p_val, %vv, %o5;
    @%p_d6 mul.f32 %o6, %o6, %alpha; @%p_d6 ld.global.b16 %sh, [%vs_ptr + 12]; @%p_d6 cvt.f32.f16 %sc, %sh; @%p_d6 ld.global.s8 %qi, [%vq_ptr + 192]; @%p_d6 cvt.rn.f32.s32 %vv, %qi; @%p_d6 mul.f32 %vv, %vv, %sc; @%p_d6 fma.rn.f32 %o6, %p_val, %vv, %o6;
    @%p_d7 mul.f32 %o7, %o7, %alpha; @%p_d7 ld.global.b16 %sh, [%vs_ptr + 14]; @%p_d7 cvt.f32.f16 %sc, %sh; @%p_d7 ld.global.s8 %qi, [%vq_ptr + 224]; @%p_d7 cvt.rn.f32.s32 %vv, %qi; @%p_d7 mul.f32 %vv, %vv, %sc; @%p_d7 fma.rn.f32 %o7, %p_val, %vv, %o7;

L_fapq8_next_t:
    add.u32 %t, %t, 8;
    bra L_fapq8_t_loop;

L_fapq8_merge_store:
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra L_fapq8_store_o;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_base, %tmp64; st.shared.f32 [%ptr], %m_i;
    add.u64 %ptr, %sl_base, %tmp64; st.shared.f32 [%ptr], %l_i;

L_fapq8_store_o:
    shl.b32 %wo_idx, %warp, 8;
    add.u32 %wo_idx, %wo_idx, %lane;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64;
    @%p_d0 st.shared.f32 [%ptr], %o0;
    @%p_d1 st.shared.f32 [%ptr + 128], %o1;
    @%p_d2 st.shared.f32 [%ptr + 256], %o2;
    @%p_d3 st.shared.f32 [%ptr + 384], %o3;
    @%p_d4 st.shared.f32 [%ptr + 512], %o4;
    @%p_d5 st.shared.f32 [%ptr + 640], %o5;
    @%p_d6 st.shared.f32 [%ptr + 768], %o6;
    @%p_d7 st.shared.f32 [%ptr + 896], %o7;

    bar.sync 0;

    setp.ge.u32 %p_oob, %r_tid, %hd;
    @%p_oob ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_fapq8_mmax:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fapq8_combine;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_fapq8_mmax;

L_fapq8_combine:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %o_tot, 0f00000000;
    mov.u32 %w, 0;
L_fapq8_cloop:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fapq8_finalize;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_fapq8_cnext;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %wo_idx, %w, 8;
    add.u32 %wo_idx, %wo_idx, %r_tid;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64; ld.shared.f32 %ow, [%ptr];
    fma.rn.f32 %o_tot, %ow, %sw, %o_tot;
L_fapq8_cnext:
    add.u32 %w, %w, 1;
    bra L_fapq8_cloop;

L_fapq8_finalize:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %o_tot, %o_tot, %inv_l;
    cvt.u64.u32 %tmp64, %r_tid;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %o_tot;
    ret;
}

.visible .entry cipanion_flash_attn_f16_paged(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u64 param_block_table,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_l[8];
    .shared .align 4 .f32 smem_o[2048];

    .reg .pred %p_oob, %p_t, %p_hi, %p_l0, %p_lpos, %p_wloop, %p_wpos;
    .reg .pred %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %h, %b, %r_tid, %warp, %lane, %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %attend_len;
    .reg .u32 %kv_group, %kv_h, %t, %l_blk, %b_off, %p_blk, %phys_t, %pos_stride, %kv_base_h, %kv_off, %qh_idx, %d, %w, %wo_idx;
    .reg .b16 %kh, %vh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %out_base, %bt_base, %bt_off, %bt_ptr, %sm_base, %sl_base, %so_base;
    .reg .u64 %tmp64, %h_off, %kv_bytes, %k_ptr, %v_ptr, %ptr, %lane_hbytes, %lane_fbytes;
    .reg .f32 %scale, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;
    .reg .f32 %kv, %vv, %m_max, %l_tot, %o_tot, %mw, %lw, %sw, %ow, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u64 %bt_base, [param_block_table];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch_size;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    add.u32 %attend_len, %start_pos, %b;
    add.u32 %attend_len, %attend_len, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_base, smem_m;
    mov.u64 %sl_base, smem_l;
    mov.u64 %so_base, smem_o;

    mad.lo.u32 %qh_idx, %b, %n_heads, %h;
    cvt.u64.u32 %tmp64, %qh_idx;
    cvt.u64.u32 %h_off, %hd;
    mul.lo.u64 %h_off, %tmp64, %h_off;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    cvt.u64.u32 %lane_hbytes, %lane;
    shl.b64 %lane_fbytes, %lane_hbytes, 2;
    shl.b64 %lane_hbytes, %lane_hbytes, 1;
    add.u64 %ptr, %q_base, %lane_fbytes;

    setp.gt.u32 %p_hi, %hd, 128;
    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.f32 %q4, 0f00000000; mov.f32 %q5, 0f00000000; mov.f32 %q6, 0f00000000; mov.f32 %q7, 0f00000000;
    @%p_d0 ld.global.f32 %q0, [%ptr];
    @%p_d1 ld.global.f32 %q1, [%ptr + 128];
    @%p_d2 ld.global.f32 %q2, [%ptr + 256];
    @%p_d3 ld.global.f32 %q3, [%ptr + 384];
    @%p_d4 ld.global.f32 %q4, [%ptr + 512];
    @%p_d5 ld.global.f32 %q5, [%ptr + 640];
    @%p_d6 ld.global.f32 %q6, [%ptr + 768];
    @%p_d7 ld.global.f32 %q7, [%ptr + 896];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_fapf16_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fapf16_merge_store;

    shr.u32 %l_blk, %t, 4;
    and.b32 %b_off, %t, 15;
    cvt.u64.u32 %bt_off, %l_blk;
    shl.b64 %bt_off, %bt_off, 2;
    add.u64 %bt_ptr, %bt_base, %bt_off;
    ld.global.u32 %p_blk, [%bt_ptr];
    shl.b32 %phys_t, %p_blk, 4;
    or.b32 %phys_t, %phys_t, %b_off;

    mad.lo.u32 %kv_off, %phys_t, %pos_stride, %kv_base_h;
    cvt.u64.u32 %kv_bytes, %kv_off;
    shl.b64 %kv_bytes, %kv_bytes, 1;
    add.u64 %k_ptr, %k_base, %kv_bytes;
    add.u64 %k_ptr, %k_ptr, %lane_hbytes;

    mov.f32 %dot, 0f00000000;
    @%p_d0 ld.global.b16 %kh, [%k_ptr];       @%p_d0 cvt.f32.f16 %kv, %kh; @%p_d0 fma.rn.f32 %dot, %q0, %kv, %dot;
    @%p_d1 ld.global.b16 %kh, [%k_ptr + 64];  @%p_d1 cvt.f32.f16 %kv, %kh; @%p_d1 fma.rn.f32 %dot, %q1, %kv, %dot;
    @%p_d2 ld.global.b16 %kh, [%k_ptr + 128]; @%p_d2 cvt.f32.f16 %kv, %kh; @%p_d2 fma.rn.f32 %dot, %q2, %kv, %dot;
    @%p_d3 ld.global.b16 %kh, [%k_ptr + 192]; @%p_d3 cvt.f32.f16 %kv, %kh; @%p_d3 fma.rn.f32 %dot, %q3, %kv, %dot;
    @!%p_hi bra L_fapf16_dot_reduce;
    @%p_d4 ld.global.b16 %kh, [%k_ptr + 256]; @%p_d4 cvt.f32.f16 %kv, %kh; @%p_d4 fma.rn.f32 %dot, %q4, %kv, %dot;
    @%p_d5 ld.global.b16 %kh, [%k_ptr + 320]; @%p_d5 cvt.f32.f16 %kv, %kh; @%p_d5 fma.rn.f32 %dot, %q5, %kv, %dot;
    @%p_d6 ld.global.b16 %kh, [%k_ptr + 384]; @%p_d6 cvt.f32.f16 %kv, %kh; @%p_d6 fma.rn.f32 %dot, %q6, %kv, %dot;
    @%p_d7 ld.global.b16 %kh, [%k_ptr + 448]; @%p_d7 cvt.f32.f16 %kv, %kh; @%p_d7 fma.rn.f32 %dot, %q7, %kv, %dot;

L_fapf16_dot_reduce:
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    add.u64 %v_ptr, %v_base, %kv_bytes;
    add.u64 %v_ptr, %v_ptr, %lane_hbytes;

    @%p_d0 mul.f32 %o0, %o0, %alpha; @%p_d0 ld.global.b16 %vh, [%v_ptr];       @%p_d0 cvt.f32.f16 %vv, %vh; @%p_d0 fma.rn.f32 %o0, %p_val, %vv, %o0;
    @%p_d1 mul.f32 %o1, %o1, %alpha; @%p_d1 ld.global.b16 %vh, [%v_ptr + 64];  @%p_d1 cvt.f32.f16 %vv, %vh; @%p_d1 fma.rn.f32 %o1, %p_val, %vv, %o1;
    @%p_d2 mul.f32 %o2, %o2, %alpha; @%p_d2 ld.global.b16 %vh, [%v_ptr + 128]; @%p_d2 cvt.f32.f16 %vv, %vh; @%p_d2 fma.rn.f32 %o2, %p_val, %vv, %o2;
    @%p_d3 mul.f32 %o3, %o3, %alpha; @%p_d3 ld.global.b16 %vh, [%v_ptr + 192]; @%p_d3 cvt.f32.f16 %vv, %vh; @%p_d3 fma.rn.f32 %o3, %p_val, %vv, %o3;
    @!%p_hi bra L_fapf16_next_t;
    @%p_d4 mul.f32 %o4, %o4, %alpha; @%p_d4 ld.global.b16 %vh, [%v_ptr + 256]; @%p_d4 cvt.f32.f16 %vv, %vh; @%p_d4 fma.rn.f32 %o4, %p_val, %vv, %o4;
    @%p_d5 mul.f32 %o5, %o5, %alpha; @%p_d5 ld.global.b16 %vh, [%v_ptr + 320]; @%p_d5 cvt.f32.f16 %vv, %vh; @%p_d5 fma.rn.f32 %o5, %p_val, %vv, %o5;
    @%p_d6 mul.f32 %o6, %o6, %alpha; @%p_d6 ld.global.b16 %vh, [%v_ptr + 384]; @%p_d6 cvt.f32.f16 %vv, %vh; @%p_d6 fma.rn.f32 %o6, %p_val, %vv, %o6;
    @%p_d7 mul.f32 %o7, %o7, %alpha; @%p_d7 ld.global.b16 %vh, [%v_ptr + 448]; @%p_d7 cvt.f32.f16 %vv, %vh; @%p_d7 fma.rn.f32 %o7, %p_val, %vv, %o7;

L_fapf16_next_t:
    add.u32 %t, %t, 8;
    bra L_fapf16_t_loop;

L_fapf16_merge_store:
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra L_fapf16_store_o;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_base, %tmp64; st.shared.f32 [%ptr], %m_i;
    add.u64 %ptr, %sl_base, %tmp64; st.shared.f32 [%ptr], %l_i;

L_fapf16_store_o:
    shl.b32 %wo_idx, %warp, 8;
    add.u32 %wo_idx, %wo_idx, %lane;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64;
    @%p_d0 st.shared.f32 [%ptr], %o0;
    @%p_d1 st.shared.f32 [%ptr + 128], %o1;
    @%p_d2 st.shared.f32 [%ptr + 256], %o2;
    @%p_d3 st.shared.f32 [%ptr + 384], %o3;
    @%p_d4 st.shared.f32 [%ptr + 512], %o4;
    @%p_d5 st.shared.f32 [%ptr + 640], %o5;
    @%p_d6 st.shared.f32 [%ptr + 768], %o6;
    @%p_d7 st.shared.f32 [%ptr + 896], %o7;

    bar.sync 0;

    setp.ge.u32 %p_oob, %r_tid, %hd;
    @%p_oob ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_fapf16_mmax:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fapf16_combine;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_fapf16_mmax;

L_fapf16_combine:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %o_tot, 0f00000000;
    mov.u32 %w, 0;
L_fapf16_cloop:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fapf16_finalize;
    cvt.u64.u32 %tmp64, %w;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_fapf16_cnext;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %wo_idx, %w, 8;
    add.u32 %wo_idx, %wo_idx, %r_tid;
    cvt.u64.u32 %tmp64, %wo_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64; ld.shared.f32 %ow, [%ptr];
    fma.rn.f32 %o_tot, %ow, %sw, %o_tot;
L_fapf16_cnext:
    add.u32 %w, %w, 1;
    bra L_fapf16_cloop;

L_fapf16_finalize:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %o_tot, %o_tot, %inv_l;
    cvt.u64.u32 %tmp64, %r_tid;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %o_tot;
    ret;
}

.visible .entry cipanion_add_inplace_f32(
    .param .u64 param_dst,
    .param .u64 param_src,
    .param .u32 param_n
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %n;
    .reg .u64 %dst, %src, %off, %p0, %p1;
    .reg .f32 %a, %b;

    ld.param.u64 %dst, [param_dst];
    ld.param.u64 %src, [param_src];
    ld.param.u32 %n, [param_n];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob ret;

    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %p0, %dst, %off;
    add.u64 %p1, %src, %off;
    ld.global.f32 %a, [%p0];
    ld.global.f32 %b, [%p1];
    add.f32 %a, %a, %b;
    st.global.f32 [%p0], %a;
    ret;
}

.visible .entry cipanion_add_bias_f32(
    .param .u64 param_y,
    .param .u64 param_bias,
    .param .u32 param_total,
    .param .u32 param_dim
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %total, %dim, %col;
    .reg .u64 %y, %bias, %off, %p0, %p1;
    .reg .f32 %a, %b;

    ld.param.u64 %y, [param_y];
    ld.param.u64 %bias, [param_bias];
    ld.param.u32 %total, [param_total];
    ld.param.u32 %dim, [param_dim];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    rem.u32 %col, %idx, %dim;
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %p0, %y, %off;
    cvt.u64.u32 %off, %col;
    shl.b64 %off, %off, 2;
    add.u64 %p1, %bias, %off;
    ld.global.f32 %a, [%p0];
    ld.global.f32 %b, [%p1];
    add.f32 %a, %a, %b;
    st.global.f32 [%p0], %a;
    ret;
}

.visible .entry cipanion_swiglu_inplace_f32(
    .param .u64 param_gate,
    .param .u64 param_up,
    .param .u32 param_n
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %n;
    .reg .u64 %gate, %up, %off, %p0, %p1;
    .reg .f32 %g, %u, %neg_g, %e, %denom, %silu, %out;

    ld.param.u64 %gate, [param_gate];
    ld.param.u64 %up, [param_up];
    ld.param.u32 %n, [param_n];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob ret;

    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %p0, %gate, %off;
    add.u64 %p1, %up, %off;
    ld.global.f32 %g, [%p0];
    ld.global.f32 %u, [%p1];

    // silu(g) = g / (1.0 + exp2(-g * log2(e)))
    neg.f32 %neg_g, %g;
    mul.f32 %neg_g, %neg_g, 0f3fb8aa3b;
    ex2.approx.f32 %e, %neg_g;
    add.f32 %denom, 0f3f800000, %e;
    div.rn.f32 %silu, %g, %denom;
    mul.f32 %out, %silu, %u;
    st.global.f32 [%p0], %out;
    ret;
}

.const .s8 cip_kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

.visible .entry cipanion_matvec_bf16(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %col, %acc_b, %shfl_b, %w_u32;
    .reg .u16 %w_u16;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %cols64, %row_off, %col64, %w_ptr, %x_ptr, %y_ptr;
    .reg .f32 %acc, %wf, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;
    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %cols64, %cols;
    mul.lo.u64 %row_off, %row64, %cols64;
    shl.b64 %row_off, %row_off, 1;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %col, %lane_id;
L_bf16_loop:
    setp.ge.u32 %p_loop, %col, %cols;
    @%p_loop bra L_bf16_reduce;

    cvt.u64.u32 %col64, %col;
    shl.b64 %w_ptr, %col64, 1;
    add.u64 %w_ptr, %w_base, %w_ptr;
    ld.global.u16 %w_u16, [%w_ptr];
    cvt.u32.u16 %w_u32, %w_u16;
    shl.b32 %w_u32, %w_u32, 16;
    mov.b32 %wf, %w_u32;

    shl.b64 %x_ptr, %col64, 2;
    add.u64 %x_ptr, %x_base, %x_ptr;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wf, %xv, %acc;

    add.u32 %col, %col, 32;
    bra L_bf16_loop;

L_bf16_reduce:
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
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

.visible .entry cipanion_matvec_iq4_nl(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %byte_idx, %shift, %qbyte, %nib, %x_idx, %acc_b, %shfl_b;
    .reg .s32 %kval_s32;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %q_ptr, %byte_idx64, %lut_base, %lut_ptr, %x_ptr, %y_ptr, %tmp64;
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
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;
    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 18;
    add.u64 %w_base, %w_base, %row_off;

    and.b32 %byte_idx, %lane_id, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane_id, 4;
    shl.b32 %shift, %shift, 2;
    mov.u64 %lut_base, cip_kvalues_iq4nl;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_iq4nl_loop:
    setp.ge.u32 %p_loop, %blk, %n_blocks;
    @%p_loop bra L_iq4nl_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 18;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    add.u64 %q_ptr, %blk_ptr, 2;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %nib, %qbyte, %shift;
    and.b32 %nib, %nib, 15;
    cvt.u64.u32 %tmp64, %nib;
    add.u64 %lut_ptr, %lut_base, %tmp64;
    ld.const.s8 %kval_s32, [%lut_ptr];
    cvt.rn.f32.s32 %qf, %kval_s32;

    shl.b32 %x_idx, %blk, 5;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];

    mul.f32 %prod, %qf, %xv;
    fma.rn.f32 %acc, %prod, %d, %acc;

    add.u32 %blk, %blk, 1;
    bra L_iq4nl_loop;

L_iq4nl_reduce:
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
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

.visible .entry cipanion_matvec_iq4_xs(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %byte_idx, %shift, %sh_u32, %sl_idx, %sl_byte, %sl_shift, %ls_lo, %ls_hi, %ls, %qbyte, %nib, %x_idx, %acc_b, %shfl_b;
    .reg .u16 %sh_u16;
    .reg .s32 %ls_s32, %kval_s32;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %q_ptr, %byte_idx64, %lut_base, %lut_ptr, %x_ptr, %y_ptr, %tmp64;
    .reg .f32 %acc, %d, %dl, %ls_f, %qf, %xv, %prod, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;
    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 136;
    add.u64 %w_base, %w_base, %row_off;

    and.b32 %byte_idx, %lane_id, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane_id, 4;
    shl.b32 %shift, %shift, 2;
    mov.u64 %lut_base, cip_kvalues_iq4nl;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_iq4xs_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_iq4xs_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 136;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.u16 %sh_u16, [%blk_ptr + 2];
    cvt.u32.u16 %sh_u32, %sh_u16;

    mov.u32 %ib, 0;
L_iq4xs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_iq4xs_blk_next;

    shr.u32 %sl_idx, %ib, 1;
    cvt.u64.u32 %tmp64, %sl_idx;
    add.u64 %tmp64, %blk_ptr, %tmp64;
    ld.global.u8 %sl_byte, [%tmp64 + 4];
    and.b32 %sl_shift, %ib, 1;
    shl.b32 %sl_shift, %sl_shift, 2;
    shr.u32 %ls_lo, %sl_byte, %sl_shift;
    and.b32 %ls_lo, %ls_lo, 15;

    shl.b32 %sl_shift, %ib, 1;
    shr.u32 %ls_hi, %sh_u32, %sl_shift;
    and.b32 %ls_hi, %ls_hi, 3;
    shl.b32 %ls_hi, %ls_hi, 4;
    or.b32 %ls, %ls_lo, %ls_hi;
    mov.b32 %ls_s32, %ls;
    sub.s32 %ls_s32, %ls_s32, 32;
    cvt.rn.f32.s32 %ls_f, %ls_s32;
    mul.f32 %dl, %d, %ls_f;

    shl.b32 %sl_idx, %ib, 4;
    cvt.u64.u32 %tmp64, %sl_idx;
    add.u64 %q_ptr, %blk_ptr, 8;
    add.u64 %q_ptr, %q_ptr, %tmp64;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %nib, %qbyte, %shift;
    and.b32 %nib, %nib, 15;
    cvt.u64.u32 %tmp64, %nib;
    add.u64 %lut_ptr, %lut_base, %tmp64;
    ld.const.s8 %kval_s32, [%lut_ptr];
    cvt.rn.f32.s32 %qf, %kval_s32;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %sl_idx, %ib, 5;
    add.u32 %x_idx, %x_idx, %sl_idx;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];

    mul.f32 %prod, %qf, %xv;
    fma.rn.f32 %acc, %prod, %dl, %acc;

    add.u32 %ib, %ib, 1;
    bra L_iq4xs_ib;

L_iq4xs_blk_next:
    add.u32 %blk, %blk, 1;
    bra L_iq4xs_blk;

L_iq4xs_reduce:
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
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

.visible .entry cipanion_f32_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_n
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %n;
    .reg .u64 %src, %dst, %off4, %off2, %ps, %pd;
    .reg .f32 %val;
    .reg .b16 %h;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %n, [param_n];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob ret;

    cvt.u64.u32 %off4, %idx;
    shl.b64 %off2, %off4, 1;
    shl.b64 %off4, %off4, 2;
    add.u64 %ps, %src, %off4;
    add.u64 %pd, %dst, %off2;
    ld.global.f32 %val, [%ps];
    cvt.rn.f16.f32 %h, %val;
    st.global.b16 [%pd], %h;
    ret;
}

// Hardware Tensor Core WMMA 64x64 4-warp (2x2 register-tiled) GEMM: Y[M, N] = X_f16[M, K] * W_f16^T[N, K]
// Each warp computes a 32x32 output tile (4x WMMA m16n16k16 fragments) with hoisted pointer increments,
// cutting global memory bandwidth by 4x and saturating Ampere/Ada/Blackwell Tensor Cores.
.visible .entry cipanion_tc_gemm_f16(
    .param .u64 param_x_f16,
    .param .u64 param_w_f16,
    .param .u64 param_y_f32,
    .param .u32 param_m,
    .param .u32 param_n,
    .param .u32 param_k,
    .param .u32 param_ld_y
)
{
    .reg .pred %p_oob, %p_loop, %p_m1, %p_n1, %p_mn1;
    .reg .u32 %r_tid, %warp, %wm, %wn, %tile_n, %tile_m, %m, %n, %k_dim, %ld_y, %k, %t2;
    .reg .u64 %x_base, %w_base, %y_base, %tm64, %tn64, %ldy64, %kdim64, %row_bytes, %y_row_bytes;
    .reg .u64 %a_ptr0, %a_ptr1, %b_ptr0, %b_ptr1, %d_ptr, %off;
    .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;
    .reg .b32 %b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7;
    .reg .b32 %b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7;
    .reg .f32 %c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7;
    .reg .f32 %c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7;
    .reg .f32 %c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7;
    .reg .f32 %c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7;

    ld.param.u64 %x_base, [param_x_f16];
    ld.param.u64 %w_base, [param_w_f16];
    ld.param.u64 %y_base, [param_y_f32];
    ld.param.u32 %m, [param_m];
    ld.param.u32 %n, [param_n];
    ld.param.u32 %k_dim, [param_k];
    ld.param.u32 %ld_y, [param_ld_y];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    shr.u32 %wm, %warp, 1;
    and.b32 %wn, %warp, 1;

    mov.u32 %tile_n, %ctaid.x;
    mov.u32 %tile_m, %ctaid.y;
    shl.b32 %tile_n, %tile_n, 6;
    shl.b32 %tile_m, %tile_m, 6;
    shl.b32 %t2, %wn, 5; add.u32 %tile_n, %tile_n, %t2;
    shl.b32 %t2, %wm, 5; add.u32 %tile_m, %tile_m, %t2;

    setp.ge.u32 %p_oob, %tile_m, %m;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %tile_n, %n;
    @%p_oob ret;

    add.u32 %t2, %tile_m, 16; setp.lt.u32 %p_m1, %t2, %m;
    add.u32 %t2, %tile_n, 16; setp.lt.u32 %p_n1, %t2, %n;
    and.pred %p_mn1, %p_m1, %p_n1;

    mov.f32 %c00_0, 0f00000000; mov.f32 %c00_1, 0f00000000; mov.f32 %c00_2, 0f00000000; mov.f32 %c00_3, 0f00000000;
    mov.f32 %c00_4, 0f00000000; mov.f32 %c00_5, 0f00000000; mov.f32 %c00_6, 0f00000000; mov.f32 %c00_7, 0f00000000;
    mov.f32 %c01_0, 0f00000000; mov.f32 %c01_1, 0f00000000; mov.f32 %c01_2, 0f00000000; mov.f32 %c01_3, 0f00000000;
    mov.f32 %c01_4, 0f00000000; mov.f32 %c01_5, 0f00000000; mov.f32 %c01_6, 0f00000000; mov.f32 %c01_7, 0f00000000;
    mov.f32 %c10_0, 0f00000000; mov.f32 %c10_1, 0f00000000; mov.f32 %c10_2, 0f00000000; mov.f32 %c10_3, 0f00000000;
    mov.f32 %c10_4, 0f00000000; mov.f32 %c10_5, 0f00000000; mov.f32 %c10_6, 0f00000000; mov.f32 %c10_7, 0f00000000;
    mov.f32 %c11_0, 0f00000000; mov.f32 %c11_1, 0f00000000; mov.f32 %c11_2, 0f00000000; mov.f32 %c11_3, 0f00000000;
    mov.f32 %c11_4, 0f00000000; mov.f32 %c11_5, 0f00000000; mov.f32 %c11_6, 0f00000000; mov.f32 %c11_7, 0f00000000;

    cvt.u64.u32 %tm64, %tile_m;
    cvt.u64.u32 %tn64, %tile_n;
    cvt.u64.u32 %ldy64, %ld_y;
    cvt.u64.u32 %kdim64, %k_dim;
    shl.b64 %row_bytes, %kdim64, 5; // 16 rows * K * 2 bytes

    mul.lo.u64 %off, %tm64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %a_ptr0, %x_base, %off;
    add.u64 %a_ptr1, %a_ptr0, %row_bytes;

    mul.lo.u64 %off, %tn64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %b_ptr0, %w_base, %off;
    add.u64 %b_ptr1, %b_ptr0, %row_bytes;

    mov.u32 %k, 0;
L_tc_k:
    setp.ge.u32 %p_loop, %k, %k_dim;
    @%p_loop bra L_tc_store;

    wmma.load.b.sync.aligned.col.m16n16k16.global.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%b_ptr0], %k_dim;
    @%p_n1 wmma.load.b.sync.aligned.col.m16n16k16.global.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%b_ptr1], %k_dim;

    wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%a_ptr0], %k_dim;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7};
    @%p_n1 wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7};

    @%p_m1 wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%a_ptr1], %k_dim;
    @%p_m1 wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7};
    @%p_mn1 wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7};

    add.u64 %a_ptr0, %a_ptr0, 32;
    add.u64 %a_ptr1, %a_ptr1, 32;
    add.u64 %b_ptr0, %b_ptr0, 32;
    add.u64 %b_ptr1, %b_ptr1, 32;
    add.u32 %k, %k, 16;
    bra L_tc_k;

L_tc_store:
    mul.lo.u64 %off, %tm64, %ldy64;
    add.u64 %off, %off, %tn64;
    shl.b64 %off, %off, 2;
    add.u64 %d_ptr, %y_base, %off;
    shl.b64 %y_row_bytes, %ldy64, 6; // 16 rows * ld_y * 4 bytes

    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr], {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, %ld_y;
    @%p_n1 wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr + 64], {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, %ld_y;
    add.u64 %d_ptr, %d_ptr, %y_row_bytes;
    @%p_m1 wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr], {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, %ld_y;
    @%p_mn1 wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr + 64], {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, %ld_y;
    ret;
}

// Fast coalesced Q4_K -> FP16 dequantizer (1 warp per 256-elem Q4_K block) for Tensor Core WMMA prefill.
.visible .entry cipanion_dequant_q4_k_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp, %qbyte, %q_lo, %q_hi;
    .reg .b16 %d_h, %dm_h, %h1, %h2;
    .reg .u64 %src, %dst, %blk_ptr, %qs_ptr, %dst_ptr, %tmp64, %lane64;
    .reg .f32 %d, %dmin, %d1, %min1, %d2, %min2, %q1f, %q2f, %w1, %w2;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 144;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 2];
    cvt.f32.f16 %dmin, %dm_h;
    ld.global.u32 %u0, [%blk_ptr + 4];
    ld.global.u32 %u1, [%blk_ptr + 8];
    ld.global.u32 %u2, [%blk_ptr + 12];
    add.u64 %qs_ptr, %blk_ptr, 16;
    add.u64 %qs_ptr, %qs_ptr, %lane64;

    // Chunk 0 (is=0,1)
    and.b32 %sc1, %u0, 63; and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1; cvt.rn.f16.f32 %h1, %w1; st.global.b16 [%dst_ptr], %h1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2; cvt.rn.f16.f32 %h2, %w2; st.global.b16 [%dst_ptr + 64], %h2;

    // Chunk 1 (is=2,3)
    shr.b32 %sc1, %u0, 16; and.b32 %sc1, %sc1, 63;
    shr.b32 %m1, %u1, 16; and.b32 %m1, %m1, 63;
    shr.b32 %sc2, %u0, 24; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 24; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 32];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1; cvt.rn.f16.f32 %h1, %w1; st.global.b16 [%dst_ptr + 128], %h1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2; cvt.rn.f16.f32 %h2, %w2; st.global.b16 [%dst_ptr + 192], %h2;

    // Chunk 2 (is=4,5)
    and.b32 %sc1, %u2, 15;
    shr.b32 %tmp, %u0, 6; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %sc1, %sc1, %tmp;
    shr.b32 %m1, %u2, 4; and.b32 %m1, %m1, 15;
    shr.b32 %tmp, %u1, 6; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %m1, %m1, %tmp;
    shr.b32 %sc2, %u2, 8; and.b32 %sc2, %sc2, 15;
    shr.b32 %tmp, %u0, 14; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %sc2, %sc2, %tmp;
    shr.b32 %m2, %u2, 12; and.b32 %m2, %m2, 15;
    shr.b32 %tmp, %u1, 14; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %m2, %m2, %tmp;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 64];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1; cvt.rn.f16.f32 %h1, %w1; st.global.b16 [%dst_ptr + 256], %h1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2; cvt.rn.f16.f32 %h2, %w2; st.global.b16 [%dst_ptr + 320], %h2;

    // Chunk 3 (is=6,7)
    shr.b32 %sc1, %u2, 16; and.b32 %sc1, %sc1, 15;
    shr.b32 %tmp, %u0, 22; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %sc1, %sc1, %tmp;
    shr.b32 %m1, %u2, 20; and.b32 %m1, %m1, 15;
    shr.b32 %tmp, %u1, 22; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %m1, %m1, %tmp;
    shr.b32 %sc2, %u2, 24; and.b32 %sc2, %sc2, 15;
    shr.b32 %tmp, %u0, 30; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %sc2, %sc2, %tmp;
    shr.b32 %m2, %u2, 28; and.b32 %m2, %m2, 15;
    shr.b32 %tmp, %u1, 30; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %m2, %m2, %tmp;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr + 96];
    and.b32 %q_lo, %qbyte, 15; shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1; cvt.rn.f16.f32 %h1, %w1; st.global.b16 [%dst_ptr + 384], %h1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2; cvt.rn.f16.f32 %h2, %w2; st.global.b16 [%dst_ptr + 448], %h2;
    ret;
}

// Fast coalesced Q6_K -> FP16 dequantizer (1 warp per 256-elem Q6_K block) for Tensor Core WMMA prefill.
.visible .entry cipanion_dequant_q6_k_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob, %p_h;
    .reg .u32 %blk, %lane, %total_blocks, %is, %half, %tmp, %ql0, %ql1, %qh_b, %q1_u, %q2_u, %q3_u, %q4_u;
    .reg .s32 %s1_i, %s2_i, %s3_i, %s4_i, %q1_s, %q2_s, %q3_s, %q4_s;
    .reg .b16 %d_h, %h_out;
    .reg .u64 %src, %dst, %blk_ptr, %ql_ptr, %qh_ptr, %sc_ptr, %dst_base, %dst_ptr, %tmp64, %lane64;
    .reg .f32 %d, %f_sc, %f_q, %w;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    shr.u32 %is, %lane, 4;
    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 210;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_base, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_base, %dst_base, %tmp64;
    add.u64 %dst_base, %dst, %dst_base;

    ld.global.b16 %d_h, [%blk_ptr + 208];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %half, 0;
L_dq6k_half:
    setp.lt.u32 %p_h, %half, 2;
    @!%p_h bra L_dq6k_done;

    shl.b32 %tmp, %half, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ql_ptr, %blk_ptr, %tmp64; add.u64 %ql_ptr, %ql_ptr, %lane64;
    ld.global.u8 %ql0, [%ql_ptr];
    ld.global.u8 %ql1, [%ql_ptr + 32];

    shl.b32 %tmp, %half, 5; add.u32 %tmp, %tmp, 128; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %qh_ptr, %blk_ptr, %tmp64; add.u64 %qh_ptr, %qh_ptr, %lane64;
    ld.global.u8 %qh_b, [%qh_ptr];

    shl.b32 %tmp, %half, 3; add.u32 %tmp, %tmp, 192; add.u32 %tmp, %tmp, %is; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %sc_ptr, %blk_ptr, %tmp64;
    ld.global.s8 %s1_i, [%sc_ptr];
    ld.global.s8 %s2_i, [%sc_ptr + 2];
    ld.global.s8 %s3_i, [%sc_ptr + 4];
    ld.global.s8 %s4_i, [%sc_ptr + 6];

    shl.b32 %tmp, %half, 8; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %dst_ptr, %dst_base, %tmp64;

    and.b32 %q1_u, %ql0, 15; and.b32 %tmp, %qh_b, 3; shl.b32 %tmp, %tmp, 4; or.b32 %q1_u, %q1_u, %tmp; mov.b32 %q1_s, %q1_u; sub.s32 %q1_s, %q1_s, 32;
    cvt.rn.f32.s32 %f_sc, %s1_i; cvt.rn.f32.s32 %f_q, %q1_s; mul.f32 %w, %f_sc, %f_q; mul.f32 %w, %w, %d; cvt.rn.f16.f32 %h_out, %w; st.global.b16 [%dst_ptr], %h_out;

    and.b32 %q2_u, %ql1, 15; shr.b32 %tmp, %qh_b, 2; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %q2_u, %q2_u, %tmp; mov.b32 %q2_s, %q2_u; sub.s32 %q2_s, %q2_s, 32;
    cvt.rn.f32.s32 %f_sc, %s2_i; cvt.rn.f32.s32 %f_q, %q2_s; mul.f32 %w, %f_sc, %f_q; mul.f32 %w, %w, %d; cvt.rn.f16.f32 %h_out, %w; st.global.b16 [%dst_ptr + 64], %h_out;

    shr.b32 %q3_u, %ql0, 4; shr.b32 %tmp, %qh_b, 4; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %q3_u, %q3_u, %tmp; mov.b32 %q3_s, %q3_u; sub.s32 %q3_s, %q3_s, 32;
    cvt.rn.f32.s32 %f_sc, %s3_i; cvt.rn.f32.s32 %f_q, %q3_s; mul.f32 %w, %f_sc, %f_q; mul.f32 %w, %w, %d; cvt.rn.f16.f32 %h_out, %w; st.global.b16 [%dst_ptr + 128], %h_out;

    shr.b32 %q4_u, %ql1, 4; shr.b32 %tmp, %qh_b, 6; and.b32 %tmp, %tmp, 3; shl.b32 %tmp, %tmp, 4; or.b32 %q4_u, %q4_u, %tmp; mov.b32 %q4_s, %q4_u; sub.s32 %q4_s, %q4_s, 32;
    cvt.rn.f32.s32 %f_sc, %s4_i; cvt.rn.f32.s32 %f_q, %q4_s; mul.f32 %w, %f_sc, %f_q; mul.f32 %w, %w, %d; cvt.rn.f16.f32 %h_out, %w; st.global.b16 [%dst_ptr + 192], %h_out;

    add.u32 %half, %half, 1;
    bra L_dq6k_half;
L_dq6k_done:
    ret;
}

// Fast coalesced Q8_0 -> FP16 dequantizer (1 warp per 32-elem Q8_0 block) for Tensor Core WMMA prefill.
.visible .entry cipanion_dequant_q8_0_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %tmp;
    .reg .s32 %qi;
    .reg .b16 %d_h, %h_out;
    .reg .u64 %src, %dst, %blk_ptr, %q_ptr, %dst_ptr, %tmp64, %lane64;
    .reg .f32 %d, %qf, %w;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 34;
    add.u64 %blk_ptr, %src, %blk_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    cvt.u64.u32 %lane64, %lane;
    add.u64 %q_ptr, %blk_ptr, 2;
    add.u64 %q_ptr, %q_ptr, %lane64;
    ld.global.s8 %qi, [%q_ptr];
    cvt.rn.f32.s32 %qf, %qi;
    mul.f32 %w, %d, %qf;
    cvt.rn.f16.f32 %h_out, %w;

    shl.b64 %dst_ptr, %tmp64, 6;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;
    st.global.b16 [%dst_ptr], %h_out;
    ret;
}

// Shared-Memory Tiled 64x128 8-warp (BK=32) Software-Pipelined Hardware Tensor Core WMMA GEMM:
//   Y[M, N] = X_f16[M, K] * W_f16^T[N, K], requires K % 32 == 0 and M, N % 16 == 0.
// Register-prefetches the next K-tile (`ld.global.v4.b32`) while Tensor Cores execute the current
// shared-memory tile, hiding global VRAM latency with zero extra shared memory footprint (15 KB/CTA).
.visible .entry cipanion_tc_gemm_f16_smem(
    .param .u64 param_x_f16,
    .param .u64 param_w_f16,
    .param .u64 param_y_f32,
    .param .u32 param_m,
    .param .u32 param_n,
    .param .u32 param_k,
    .param .u32 param_ld_y
)
{
    .shared .align 16 .b8 smem_a[5120];
    .shared .align 16 .b8 smem_b[10240];

    .reg .pred %p_loop, %p_has_k, %p_ga, %p_gb0, %p_gb1, %p_m0, %p_n0, %p_mn00, %p_m1, %p_n1, %p_mn11;
    .reg .u32 %r_tid, %warp, %wm, %wn, %cta_m, %cta_n, %tile_m, %tile_n;
    .reg .u32 %m, %n, %k_dim, %ld_y, %k, %sm_ld, %t2;
    .reg .u32 %load_row, %load_col, %ga_row, %gb_row0, %gb_row1;
    .reg .b32 %va0, %va1, %va2, %va3;
    .reg .b32 %vb0_0, %vb0_1, %vb0_2, %vb0_3;
    .reg .b32 %vb1_0, %vb1_1, %vb1_2, %vb1_3;
    .reg .u64 %x_base, %w_base, %y_base, %kdim64, %tmp64, %off, %col_bytes;
    .reg .u64 %ga_ptr, %gb_ptr0, %gb_ptr1, %sm_a_base, %sm_b_base, %sm_a_st, %sm_b_st0, %sm_b_st1;
    .reg .u64 %sm_a_w0, %sm_a_w1, %sm_b_w0, %sm_b_w1, %d_ptr, %tm64, %tn64, %ldy64, %y_row_bytes;
    .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;
    .reg .b32 %b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7;
    .reg .b32 %b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7;
    .reg .f32 %c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7;
    .reg .f32 %c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7;
    .reg .f32 %c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7;
    .reg .f32 %c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7;

    ld.param.u64 %x_base, [param_x_f16];
    ld.param.u64 %w_base, [param_w_f16];
    ld.param.u64 %y_base, [param_y_f32];
    ld.param.u32 %m, [param_m];
    ld.param.u32 %n, [param_n];
    ld.param.u32 %k_dim, [param_k];
    ld.param.u32 %ld_y, [param_ld_y];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    shr.u32 %wm, %warp, 2;
    and.b32 %wn, %warp, 3;

    mov.u32 %cta_n, %ctaid.x;
    mov.u32 %cta_m, %ctaid.y;
    shl.b32 %cta_n, %cta_n, 7;
    shl.b32 %cta_m, %cta_m, 6;
    shl.b32 %t2, %wm, 5; add.u32 %tile_m, %cta_m, %t2;
    shl.b32 %t2, %wn, 5; add.u32 %tile_n, %cta_n, %t2;

    mov.f32 %c00_0, 0f00000000; mov.f32 %c00_1, 0f00000000; mov.f32 %c00_2, 0f00000000; mov.f32 %c00_3, 0f00000000;
    mov.f32 %c00_4, 0f00000000; mov.f32 %c00_5, 0f00000000; mov.f32 %c00_6, 0f00000000; mov.f32 %c00_7, 0f00000000;
    mov.f32 %c01_0, 0f00000000; mov.f32 %c01_1, 0f00000000; mov.f32 %c01_2, 0f00000000; mov.f32 %c01_3, 0f00000000;
    mov.f32 %c01_4, 0f00000000; mov.f32 %c01_5, 0f00000000; mov.f32 %c01_6, 0f00000000; mov.f32 %c01_7, 0f00000000;
    mov.f32 %c10_0, 0f00000000; mov.f32 %c10_1, 0f00000000; mov.f32 %c10_2, 0f00000000; mov.f32 %c10_3, 0f00000000;
    mov.f32 %c10_4, 0f00000000; mov.f32 %c10_5, 0f00000000; mov.f32 %c10_6, 0f00000000; mov.f32 %c10_7, 0f00000000;
    mov.f32 %c11_0, 0f00000000; mov.f32 %c11_1, 0f00000000; mov.f32 %c11_2, 0f00000000; mov.f32 %c11_3, 0f00000000;
    mov.f32 %c11_4, 0f00000000; mov.f32 %c11_5, 0f00000000; mov.f32 %c11_6, 0f00000000; mov.f32 %c11_7, 0f00000000;

    setp.gt.u32 %p_has_k, %k_dim, 0;
    @!%p_has_k bra L_tcs_store;

    shr.u32 %load_row, %r_tid, 2;
    and.b32 %load_col, %r_tid, 3;
    cvt.u64.u32 %col_bytes, %load_col;
    shl.b64 %col_bytes, %col_bytes, 4;

    mov.u64 %sm_a_base, smem_a;
    mov.u64 %sm_b_base, smem_b;
    cvt.u64.u32 %tmp64, %load_row;
    mul.lo.u64 %off, %tmp64, 80;
    add.u64 %off, %off, %col_bytes;
    add.u64 %sm_a_st, %sm_a_base, %off;
    add.u64 %sm_b_st0, %sm_b_base, %off;
    add.u64 %sm_b_st1, %sm_b_st0, 5120;

    cvt.u64.u32 %tmp64, %wm;
    mul.lo.u64 %off, %tmp64, 2560;
    add.u64 %sm_a_w0, %sm_a_base, %off;
    add.u64 %sm_a_w1, %sm_a_w0, 1280;

    cvt.u64.u32 %tmp64, %wn;
    mul.lo.u64 %off, %tmp64, 2560;
    add.u64 %sm_b_w0, %sm_b_base, %off;
    add.u64 %sm_b_w1, %sm_b_w0, 1280;

    cvt.u64.u32 %kdim64, %k_dim;
    add.u32 %ga_row, %cta_m, %load_row;
    setp.lt.u32 %p_ga, %ga_row, %m;
    cvt.u64.u32 %tmp64, %ga_row;
    mul.lo.u64 %off, %tmp64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %ga_ptr, %x_base, %off;
    add.u64 %ga_ptr, %ga_ptr, %col_bytes;

    add.u32 %gb_row0, %cta_n, %load_row;
    setp.lt.u32 %p_gb0, %gb_row0, %n;
    cvt.u64.u32 %tmp64, %gb_row0;
    mul.lo.u64 %off, %tmp64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %gb_ptr0, %w_base, %off;
    add.u64 %gb_ptr0, %gb_ptr0, %col_bytes;

    add.u32 %gb_row1, %gb_row0, 64;
    setp.lt.u32 %p_gb1, %gb_row1, %n;
    cvt.u64.u32 %tmp64, %gb_row1;
    mul.lo.u64 %off, %tmp64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %gb_ptr1, %w_base, %off;
    add.u64 %gb_ptr1, %gb_ptr1, %col_bytes;

    mov.u32 %sm_ld, 40;

    // Prologue: load K=0 into shared memory
    mov.b32 %va0, 0; mov.b32 %va1, 0; mov.b32 %va2, 0; mov.b32 %va3, 0;
    @%p_ga ld.global.v4.b32 {%va0, %va1, %va2, %va3}, [%ga_ptr];
    st.shared.v4.b32 [%sm_a_st], {%va0, %va1, %va2, %va3};
    mov.b32 %vb0_0, 0; mov.b32 %vb0_1, 0; mov.b32 %vb0_2, 0; mov.b32 %vb0_3, 0;
    @%p_gb0 ld.global.v4.b32 {%vb0_0, %vb0_1, %vb0_2, %vb0_3}, [%gb_ptr0];
    st.shared.v4.b32 [%sm_b_st0], {%vb0_0, %vb0_1, %vb0_2, %vb0_3};
    mov.b32 %vb1_0, 0; mov.b32 %vb1_1, 0; mov.b32 %vb1_2, 0; mov.b32 %vb1_3, 0;
    @%p_gb1 ld.global.v4.b32 {%vb1_0, %vb1_1, %vb1_2, %vb1_3}, [%gb_ptr1];
    st.shared.v4.b32 [%sm_b_st1], {%vb1_0, %vb1_1, %vb1_2, %vb1_3};
    bar.sync 0;

    mov.u32 %k, 32;
L_tcs_k:
    setp.ge.u32 %p_loop, %k, %k_dim;
    @%p_loop bra L_tcs_epilogue_mma;

    // Overlap: issue next tile global loads into registers BEFORE Tensor Core MMA on current smem tile
    add.u64 %ga_ptr, %ga_ptr, 64;
    add.u64 %gb_ptr0, %gb_ptr0, 64;
    add.u64 %gb_ptr1, %gb_ptr1, 64;
    mov.b32 %va0, 0; mov.b32 %va1, 0; mov.b32 %va2, 0; mov.b32 %va3, 0;
    @%p_ga ld.global.v4.b32 {%va0, %va1, %va2, %va3}, [%ga_ptr];
    mov.b32 %vb0_0, 0; mov.b32 %vb0_1, 0; mov.b32 %vb0_2, 0; mov.b32 %vb0_3, 0;
    @%p_gb0 ld.global.v4.b32 {%vb0_0, %vb0_1, %vb0_2, %vb0_3}, [%gb_ptr0];
    mov.b32 %vb1_0, 0; mov.b32 %vb1_1, 0; mov.b32 %vb1_2, 0; mov.b32 %vb1_3, 0;
    @%p_gb1 ld.global.v4.b32 {%vb1_0, %vb1_1, %vb1_2, %vb1_3}, [%gb_ptr1];

    // k_sub = 0..16
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7};

    // k_sub = 16..32
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0 + 32], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1 + 32], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7};

    bar.sync 0;

    st.shared.v4.b32 [%sm_a_st], {%va0, %va1, %va2, %va3};
    st.shared.v4.b32 [%sm_b_st0], {%vb0_0, %vb0_1, %vb0_2, %vb0_3};
    st.shared.v4.b32 [%sm_b_st1], {%vb1_0, %vb1_1, %vb1_2, %vb1_3};
    bar.sync 0;

    add.u32 %k, %k, 32;
    bra L_tcs_k;

L_tcs_epilogue_mma:
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7};

    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0 + 32], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1 + 32], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7};

L_tcs_store:
    setp.lt.u32 %p_m0, %tile_m, %m;
    setp.lt.u32 %p_n0, %tile_n, %n;
    and.pred %p_mn00, %p_m0, %p_n0;
    @!%p_mn00 ret;

    add.u32 %t2, %tile_m, 16; setp.lt.u32 %p_m1, %t2, %m;
    add.u32 %t2, %tile_n, 16; setp.lt.u32 %p_n1, %t2, %n;
    and.pred %p_mn11, %p_m1, %p_n1;

    cvt.u64.u32 %tm64, %tile_m;
    cvt.u64.u32 %tn64, %tile_n;
    cvt.u64.u32 %ldy64, %ld_y;
    mul.lo.u64 %off, %tm64, %ldy64;
    add.u64 %off, %off, %tn64;
    shl.b64 %off, %off, 2;
    add.u64 %d_ptr, %y_base, %off;
    shl.b64 %y_row_bytes, %ldy64, 6;

    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr], {%c00_0, %c00_1, %c00_2, %c00_3, %c00_4, %c00_5, %c00_6, %c00_7}, %ld_y;
    @%p_n1 wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr + 64], {%c01_0, %c01_1, %c01_2, %c01_3, %c01_4, %c01_5, %c01_6, %c01_7}, %ld_y;
    add.u64 %d_ptr, %d_ptr, %y_row_bytes;
    @%p_m1 wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr], {%c10_0, %c10_1, %c10_2, %c10_3, %c10_4, %c10_5, %c10_6, %c10_7}, %ld_y;
    @%p_mn11 wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d_ptr + 64], {%c11_0, %c11_1, %c11_2, %c11_3, %c11_4, %c11_5, %c11_6, %c11_7}, %ld_y;
    ret;
}

// Software-Pipelined 64x128 8-Warp WMMA Tensor Core GEMM with FP16 Accumulators (`m16n16k16.f16.f16`).
// Unlocks 2x Tensor Core throughput on consumer GeForce Ampere/Ada GPUs (512 vs 256 FLOP/clk/SM)
// and halves accumulator register pressure (16 vs 32 regs/thread), converting via warp-private smem staging to F32.
.visible .entry cipanion_tc_gemm_f16_acc_smem(
    .param .u64 param_x_f16,
    .param .u64 param_w_f16,
    .param .u64 param_y_f32,
    .param .u32 param_m,
    .param .u32 param_n,
    .param .u32 param_k,
    .param .u32 param_ld_y
)
{
    .shared .align 16 .b8 smem_a[5120];
    .shared .align 16 .b8 smem_b[10240];

    .reg .pred %p_loop, %p_has_k, %p_ga, %p_gb0, %p_gb1, %p_m0, %p_n0, %p_mn00, %p_m1, %p_n1, %p_mn11, %p_st;
    .reg .u32 %r_tid, %warp, %lane, %lane_r, %lane_c, %wm, %wn, %cta_m, %cta_n, %tile_m, %tile_n;
    .reg .u32 %m, %n, %k_dim, %ld_y, %k, %sm_ld, %t2, %grow, %gcol;
    .reg .u32 %load_row, %load_col, %ga_row, %gb_row0, %gb_row1;
    .reg .b32 %va0, %va1, %va2, %va3;
    .reg .b32 %vb0_0, %vb0_1, %vb0_2, %vb0_3;
    .reg .b32 %vb1_0, %vb1_1, %vb1_2, %vb1_3;
    .reg .u64 %x_base, %w_base, %y_base, %kdim64, %tmp64, %off, %col_bytes;
    .reg .u64 %ga_ptr, %gb_ptr0, %gb_ptr1, %sm_a_base, %sm_b_base, %sm_a_st, %sm_b_st0, %sm_b_st1;
    .reg .u64 %sm_a_w0, %sm_a_w1, %sm_b_w0, %sm_b_w1, %sm_w_out, %sm_lane_rd, %d_ptr, %ldy64, %y_row_bytes;
    .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;
    .reg .b32 %b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7;
    .reg .b32 %b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7;
    .reg .b32 %c00_0, %c00_1, %c00_2, %c00_3;
    .reg .b32 %c01_0, %c01_1, %c01_2, %c01_3;
    .reg .b32 %c10_0, %c10_1, %c10_2, %c10_3;
    .reg .b32 %c11_0, %c11_1, %c11_2, %c11_3;
    .reg .b32 %pk0, %pk1, %pk2, %pk3;
    .reg .b16 %h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7;
    .reg .f32 %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7;

    ld.param.u64 %x_base, [param_x_f16];
    ld.param.u64 %w_base, [param_w_f16];
    ld.param.u64 %y_base, [param_y_f32];
    ld.param.u32 %m, [param_m];
    ld.param.u32 %n, [param_n];
    ld.param.u32 %k_dim, [param_k];
    ld.param.u32 %ld_y, [param_ld_y];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %wm, %warp, 2;
    and.b32 %wn, %warp, 3;

    mov.u32 %cta_n, %ctaid.x;
    mov.u32 %cta_m, %ctaid.y;
    shl.b32 %cta_n, %cta_n, 7;
    shl.b32 %cta_m, %cta_m, 6;
    shl.b32 %t2, %wm, 5; add.u32 %tile_m, %cta_m, %t2;
    shl.b32 %t2, %wn, 5; add.u32 %tile_n, %cta_n, %t2;

    mov.b32 %c00_0, 0; mov.b32 %c00_1, 0; mov.b32 %c00_2, 0; mov.b32 %c00_3, 0;
    mov.b32 %c01_0, 0; mov.b32 %c01_1, 0; mov.b32 %c01_2, 0; mov.b32 %c01_3, 0;
    mov.b32 %c10_0, 0; mov.b32 %c10_1, 0; mov.b32 %c10_2, 0; mov.b32 %c10_3, 0;
    mov.b32 %c11_0, 0; mov.b32 %c11_1, 0; mov.b32 %c11_2, 0; mov.b32 %c11_3, 0;

    mov.u64 %sm_a_base, smem_a;
    mov.u64 %sm_b_base, smem_b;

    setp.gt.u32 %p_has_k, %k_dim, 0;
    @!%p_has_k bra L_tcs16_store;

    shr.u32 %load_row, %r_tid, 2;
    and.b32 %load_col, %r_tid, 3;
    cvt.u64.u32 %col_bytes, %load_col;
    shl.b64 %col_bytes, %col_bytes, 4;

    cvt.u64.u32 %tmp64, %load_row;
    mul.lo.u64 %off, %tmp64, 80;
    add.u64 %off, %off, %col_bytes;
    add.u64 %sm_a_st, %sm_a_base, %off;
    add.u64 %sm_b_st0, %sm_b_base, %off;
    add.u64 %sm_b_st1, %sm_b_st0, 5120;

    cvt.u64.u32 %tmp64, %wm;
    mul.lo.u64 %off, %tmp64, 2560;
    add.u64 %sm_a_w0, %sm_a_base, %off;
    add.u64 %sm_a_w1, %sm_a_w0, 1280;

    cvt.u64.u32 %tmp64, %wn;
    mul.lo.u64 %off, %tmp64, 2560;
    add.u64 %sm_b_w0, %sm_b_base, %off;
    add.u64 %sm_b_w1, %sm_b_w0, 1280;

    cvt.u64.u32 %kdim64, %k_dim;
    add.u32 %ga_row, %cta_m, %load_row;
    setp.lt.u32 %p_ga, %ga_row, %m;
    cvt.u64.u32 %tmp64, %ga_row;
    mul.lo.u64 %off, %tmp64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %ga_ptr, %x_base, %off;
    add.u64 %ga_ptr, %ga_ptr, %col_bytes;

    add.u32 %gb_row0, %cta_n, %load_row;
    setp.lt.u32 %p_gb0, %gb_row0, %n;
    cvt.u64.u32 %tmp64, %gb_row0;
    mul.lo.u64 %off, %tmp64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %gb_ptr0, %w_base, %off;
    add.u64 %gb_ptr0, %gb_ptr0, %col_bytes;

    add.u32 %gb_row1, %gb_row0, 64;
    setp.lt.u32 %p_gb1, %gb_row1, %n;
    cvt.u64.u32 %tmp64, %gb_row1;
    mul.lo.u64 %off, %tmp64, %kdim64; shl.b64 %off, %off, 1;
    add.u64 %gb_ptr1, %w_base, %off;
    add.u64 %gb_ptr1, %gb_ptr1, %col_bytes;

    mov.u32 %sm_ld, 40;

    // Prologue: load K=0 into shared memory
    mov.b32 %va0, 0; mov.b32 %va1, 0; mov.b32 %va2, 0; mov.b32 %va3, 0;
    @%p_ga ld.global.v4.b32 {%va0, %va1, %va2, %va3}, [%ga_ptr];
    st.shared.v4.b32 [%sm_a_st], {%va0, %va1, %va2, %va3};
    mov.b32 %vb0_0, 0; mov.b32 %vb0_1, 0; mov.b32 %vb0_2, 0; mov.b32 %vb0_3, 0;
    @%p_gb0 ld.global.v4.b32 {%vb0_0, %vb0_1, %vb0_2, %vb0_3}, [%gb_ptr0];
    st.shared.v4.b32 [%sm_b_st0], {%vb0_0, %vb0_1, %vb0_2, %vb0_3};
    mov.b32 %vb1_0, 0; mov.b32 %vb1_1, 0; mov.b32 %vb1_2, 0; mov.b32 %vb1_3, 0;
    @%p_gb1 ld.global.v4.b32 {%vb1_0, %vb1_1, %vb1_2, %vb1_3}, [%gb_ptr1];
    st.shared.v4.b32 [%sm_b_st1], {%vb1_0, %vb1_1, %vb1_2, %vb1_3};
    bar.sync 0;

    mov.u32 %k, 32;
L_tcs16_k:
    setp.ge.u32 %p_loop, %k, %k_dim;
    @%p_loop bra L_tcs16_epilogue_mma;

    add.u64 %ga_ptr, %ga_ptr, 64;
    add.u64 %gb_ptr0, %gb_ptr0, 64;
    add.u64 %gb_ptr1, %gb_ptr1, 64;
    mov.b32 %va0, 0; mov.b32 %va1, 0; mov.b32 %va2, 0; mov.b32 %va3, 0;
    @%p_ga ld.global.v4.b32 {%va0, %va1, %va2, %va3}, [%ga_ptr];
    mov.b32 %vb0_0, 0; mov.b32 %vb0_1, 0; mov.b32 %vb0_2, 0; mov.b32 %vb0_3, 0;
    @%p_gb0 ld.global.v4.b32 {%vb0_0, %vb0_1, %vb0_2, %vb0_3}, [%gb_ptr0];
    mov.b32 %vb1_0, 0; mov.b32 %vb1_1, 0; mov.b32 %vb1_2, 0; mov.b32 %vb1_3, 0;
    @%p_gb1 ld.global.v4.b32 {%vb1_0, %vb1_1, %vb1_2, %vb1_3}, [%gb_ptr1];

    // k_sub = 0..16 (FP16-accumulate Tensor Core MMA @ 2x rate!)
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c00_0, %c00_1, %c00_2, %c00_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c01_0, %c01_1, %c01_2, %c01_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c10_0, %c10_1, %c10_2, %c10_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c11_0, %c11_1, %c11_2, %c11_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3};

    // k_sub = 16..32
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0 + 32], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1 + 32], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c00_0, %c00_1, %c00_2, %c00_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c01_0, %c01_1, %c01_2, %c01_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c10_0, %c10_1, %c10_2, %c10_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c11_0, %c11_1, %c11_2, %c11_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3};

    bar.sync 0;

    st.shared.v4.b32 [%sm_a_st], {%va0, %va1, %va2, %va3};
    st.shared.v4.b32 [%sm_b_st0], {%vb0_0, %vb0_1, %vb0_2, %vb0_3};
    st.shared.v4.b32 [%sm_b_st1], {%vb1_0, %vb1_1, %vb1_2, %vb1_3};
    bar.sync 0;

    add.u32 %k, %k, 32;
    bra L_tcs16_k;

L_tcs16_epilogue_mma:
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c00_0, %c00_1, %c00_2, %c00_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c01_0, %c01_1, %c01_2, %c01_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c10_0, %c10_1, %c10_2, %c10_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c11_0, %c11_1, %c11_2, %c11_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3};

    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, [%sm_b_w0 + 32], %sm_ld;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, [%sm_b_w1 + 32], %sm_ld;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w0 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c00_0, %c00_1, %c00_2, %c00_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c00_0, %c00_1, %c00_2, %c00_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c01_0, %c01_1, %c01_2, %c01_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c01_0, %c01_1, %c01_2, %c01_3};
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_a_w1 + 32], %sm_ld;
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c10_0, %c10_1, %c10_2, %c10_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0_0, %b0_1, %b0_2, %b0_3, %b0_4, %b0_5, %b0_6, %b0_7}, {%c10_0, %c10_1, %c10_2, %c10_3};
    wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%c11_0, %c11_1, %c11_2, %c11_3}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b1_0, %b1_1, %b1_2, %b1_3, %b1_4, %b1_5, %b1_6, %b1_7}, {%c11_0, %c11_1, %c11_2, %c11_3};

    bar.sync 0;

L_tcs16_store:
    setp.lt.u32 %p_m0, %tile_m, %m;
    setp.lt.u32 %p_n0, %tile_n, %n;
    and.pred %p_mn00, %p_m0, %p_n0;
    @!%p_mn00 ret;

    add.u32 %t2, %tile_m, 16; setp.lt.u32 %p_m1, %t2, %m;
    add.u32 %t2, %tile_n, 16; setp.lt.u32 %p_n1, %t2, %n;
    and.pred %p_mn11, %p_m1, %p_n1;

    // Warp-private 512-byte FP16 staging inside smem_a[5120] (8 warps x 512B = 4096B).
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %off, %tmp64, 9;
    add.u64 %sm_w_out, %sm_a_base, %off;
    cvt.u64.u32 %tmp64, %lane;
    shl.b64 %off, %tmp64, 4;
    add.u64 %sm_lane_rd, %sm_w_out, %off;

    shr.u32 %lane_r, %lane, 1;
    and.b32 %lane_c, %lane, 1;
    shl.b32 %lane_c, %lane_c, 3;

    add.u32 %grow, %tile_m, %lane_r;
    add.u32 %gcol, %tile_n, %lane_c;
    cvt.u64.u32 %ldy64, %ld_y;
    cvt.u64.u32 %tmp64, %grow;
    mul.lo.u64 %off, %tmp64, %ldy64;
    cvt.u64.u32 %tmp64, %gcol;
    add.u64 %off, %off, %tmp64;
    shl.b64 %off, %off, 2;
    add.u64 %d_ptr, %y_base, %off;
    shl.b64 %y_row_bytes, %ldy64, 6;

    // Subtile (0, 0)
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f16 [%sm_w_out], {%c00_0, %c00_1, %c00_2, %c00_3}, 16;
    bar.warp.sync 0xffffffff;
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%sm_lane_rd];
    mov.b32 {%h0, %h1}, %pk0; mov.b32 {%h2, %h3}, %pk1;
    mov.b32 {%h4, %h5}, %pk2; mov.b32 {%h6, %h7}, %pk3;
    cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;
    cvt.f32.f16 %f4, %h4; cvt.f32.f16 %f5, %h5; cvt.f32.f16 %f6, %h6; cvt.f32.f16 %f7, %h7;
    setp.lt.u32 %p_st, %grow, %m;
    @%p_st st.global.v4.f32 [%d_ptr], {%f0, %f1, %f2, %f3};
    @%p_st st.global.v4.f32 [%d_ptr + 16], {%f4, %f5, %f6, %f7};

    // Subtile (0, 1)
    @!%p_n1 bra L_tcs16_st_row1;
    bar.warp.sync 0xffffffff;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f16 [%sm_w_out], {%c01_0, %c01_1, %c01_2, %c01_3}, 16;
    bar.warp.sync 0xffffffff;
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%sm_lane_rd];
    mov.b32 {%h0, %h1}, %pk0; mov.b32 {%h2, %h3}, %pk1;
    mov.b32 {%h4, %h5}, %pk2; mov.b32 {%h6, %h7}, %pk3;
    cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;
    cvt.f32.f16 %f4, %h4; cvt.f32.f16 %f5, %h5; cvt.f32.f16 %f6, %h6; cvt.f32.f16 %f7, %h7;
    @%p_st st.global.v4.f32 [%d_ptr + 64], {%f0, %f1, %f2, %f3};
    @%p_st st.global.v4.f32 [%d_ptr + 80], {%f4, %f5, %f6, %f7};

L_tcs16_st_row1:
    @!%p_m1 ret;
    add.u64 %d_ptr, %d_ptr, %y_row_bytes;
    add.u32 %grow, %grow, 16;
    setp.lt.u32 %p_st, %grow, %m;

    // Subtile (1, 0)
    bar.warp.sync 0xffffffff;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f16 [%sm_w_out], {%c10_0, %c10_1, %c10_2, %c10_3}, 16;
    bar.warp.sync 0xffffffff;
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%sm_lane_rd];
    mov.b32 {%h0, %h1}, %pk0; mov.b32 {%h2, %h3}, %pk1;
    mov.b32 {%h4, %h5}, %pk2; mov.b32 {%h6, %h7}, %pk3;
    cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;
    cvt.f32.f16 %f4, %h4; cvt.f32.f16 %f5, %h5; cvt.f32.f16 %f6, %h6; cvt.f32.f16 %f7, %h7;
    @%p_st st.global.v4.f32 [%d_ptr], {%f0, %f1, %f2, %f3};
    @%p_st st.global.v4.f32 [%d_ptr + 16], {%f4, %f5, %f6, %f7};

    // Subtile (1, 1)
    @!%p_mn11 ret;
    bar.warp.sync 0xffffffff;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f16 [%sm_w_out], {%c11_0, %c11_1, %c11_2, %c11_3}, 16;
    bar.warp.sync 0xffffffff;
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%sm_lane_rd];
    mov.b32 {%h0, %h1}, %pk0; mov.b32 {%h2, %h3}, %pk1;
    mov.b32 {%h4, %h5}, %pk2; mov.b32 {%h6, %h7}, %pk3;
    cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;
    cvt.f32.f16 %f4, %h4; cvt.f32.f16 %f5, %h5; cvt.f32.f16 %f6, %h6; cvt.f32.f16 %f7, %h7;
    @%p_st st.global.v4.f32 [%d_ptr + 64], {%f0, %f1, %f2, %f3};
    @%p_st st.global.v4.f32 [%d_ptr + 80], {%f4, %f5, %f6, %f7};
    ret;
}

// FlashAttention-2 Tensor Core WMMA Prefill (FP16 KV-Cache, Br=16, Bc=32, 2 warps, 21.8 KB smem = 4 CTAs/SM).
// Vectorized 128-bit Q/O and 64-bit K/V loads, aliased smem_s inside smem_kv, and register-cached P fragments.
.visible .entry cipanion_flash_attn_prefill_tc_f16(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .f32 param_scale
)
{
    .shared .align 16 .b8 smem_q[4352];
    .shared .align 16 .b8 smem_kv[8704];
    .shared .align 16 .b8 smem_o[8192];
    .shared .align 16 .b8 smem_p[1024];
    .shared .align 4 .f32 smem_m[16];
    .shared .align 4 .f32 smem_l[16];

    .reg .pred %p_oob, %p_r, %p_c, %p_valid, %p_vc, %p_kvt, %p_d, %p_sm_ri, %p_kvalid, %p_lpos, %p_rescale, %p_l0, %p_init;
    .reg .u32 %h, %qb, %q_base_row, %r_tid, %warp, %lane;
    .reg .u32 %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %max_q_valid, %max_attend;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %r, %c4, %ri, %q_row, %k_row, %kv_t, %d;
    .reg .u32 %q_pos, %k_pos, %qh_idx, %kv_off, %ld_136, %ld_128, %ld_32, %t_u32;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .b32 %pk0, %pk1, %f_b, %shfl_b;
    .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;
    .reg .b32 %pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7;
    .reg .b32 %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7;
    .reg .f32 %c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7;
    .reg .f32 %f0, %f1, %f2, %f3;
    .reg .u64 %q_base, %k_base, %v_base, %out_base;
    .reg .u64 %sm_q, %sm_kv, %sm_o, %sm_p, %sm_m, %sm_l;
    .reg .u64 %ptr, %ptr2, %gptr, %tmp64, %tmp64_2;
    .reg .f32 %scale, %s_val, %m_tile, %shfl_v, %m_old, %l_old, %m_new, %diff, %alpha, %p_val, %l_tile, %l_new, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %qb, %ctaid.y;
    shl.b32 %q_base_row, %qb, 4;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %q_base_row, %batch_size;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    sub.u32 %max_q_valid, %batch_size, %q_base_row;
    min.u32 %max_q_valid, %max_q_valid, 16;
    add.u32 %max_attend, %start_pos, %q_base_row;
    add.u32 %max_attend, %max_attend, %max_q_valid;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_q, smem_q;
    mov.u64 %sm_kv, smem_kv;
    mov.u64 %sm_o, smem_o;
    mov.u64 %sm_p, smem_p;
    mov.u64 %sm_m, smem_m;
    mov.u64 %sm_l, smem_l;
    mov.u32 %ld_136, 136;
    mov.u32 %ld_128, 128;
    mov.u32 %ld_32, 32;

    // 1. Initialize m/l & vectorized load Q[q_base_row..+16, 0..hd] -> smem_q & zero smem_o
    setp.lt.u32 %p_init, %r_tid, 16;
    @%p_init cvt.u64.u32 %tmp64, %r_tid;
    @%p_init shl.b64 %tmp64, %tmp64, 2;
    @%p_init add.u64 %ptr, %sm_m, %tmp64;
    @%p_init st.shared.f32 [%ptr], 0ff1800000;
    @%p_init add.u64 %ptr, %sm_l, %tmp64;
    @%p_init st.shared.f32 [%ptr], 0f00000000;

    mov.u32 %r, %warp;
L_fa16_q_row:
    setp.lt.u32 %p_r, %r, 16;
    @!%p_r bra L_fa16_q_done;
    add.u32 %q_row, %q_base_row, %r;
    setp.lt.u32 %p_valid, %q_row, %batch_size;
    and.pred %p_vc, %p_valid, %p_c;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
    @%p_vc mad.lo.u32 %qh_idx, %q_row, %n_heads, %h;
    @%p_vc mad.lo.u32 %t_u32, %qh_idx, %hd, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc shl.b64 %tmp64, %tmp64, 2;
    @%p_vc add.u64 %gptr, %q_base, %tmp64;
    @%p_vc ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%gptr];
    @%p_vc cvt.rn.f16.f32 %h0, %f0;
    @%p_vc cvt.rn.f16.f32 %h1, %f1;
    @%p_vc cvt.rn.f16.f32 %h2, %f2;
    @%p_vc cvt.rn.f16.f32 %h3, %f3;
    @%p_vc mov.b32 %pk0, {%h0, %h1};
    @%p_vc mov.b32 %pk1, {%h2, %h3};
    @%p_c mad.lo.u32 %t_u32, %r, 136, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %sm_q, %tmp64;
    @%p_c st.shared.v2.b32 [%ptr], {%pk0, %pk1};
    @%p_c shl.b32 %t_u32, %r, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c mov.f32 %f0, 0f00000000;
    @%p_c st.shared.v4.f32 [%ptr], {%f0, %f0, %f0, %f0};
    add.u32 %r, %r, 4;
    bra L_fa16_q_row;
L_fa16_q_done:
    bar.sync 0;

    // 2. Tile loop over KV positions kv_t = 0..max_attend step 32
    mov.u32 %kv_t, 0;
L_fa16_kvt_loop:
    setp.lt.u32 %p_kvt, %kv_t, %max_attend;
    @!%p_kvt bra L_fa16_epilogue;

    // 2a. Vectorized load K[kv_t..+32, 0..hd] -> smem_kv (4 warps x 8 rows)
    mov.u32 %r, %warp;
L_fa16_lk_row:
    setp.lt.u32 %p_r, %r, 32;
    @!%p_r bra L_fa16_lk_done;
    add.u32 %k_row, %kv_t, %r;
    setp.lt.u32 %p_valid, %k_row, %max_attend;
    and.pred %p_vc, %p_valid, %p_c;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
    @%p_vc mad.lo.u32 %kv_off, %k_row, %pos_stride, %kv_base_h;
    @%p_vc add.u32 %t_u32, %kv_off, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc shl.b64 %tmp64, %tmp64, 1;
    @%p_vc add.u64 %gptr, %k_base, %tmp64;
    @%p_vc ld.global.v2.b32 {%pk0, %pk1}, [%gptr];
    @%p_c mad.lo.u32 %t_u32, %r, 136, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %sm_kv, %tmp64;
    @%p_c st.shared.v2.b32 [%ptr], {%pk0, %pk1};
    add.u32 %r, %r, 4;
    bra L_fa16_lk_row;
L_fa16_lk_done:
    bar.sync 0;

    // 2b. S[16x32] = Q[16xhd] * K[32xhd]^T (warp 0 -> cols 0..16, warp 1 -> cols 16..32)
    setp.lt.u32 %p_d, %warp, 2;
    @!%p_d bra L_fa16_qk_skip;
    mov.f32 %c0, 0f00000000; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;
    mov.f32 %c4f, 0f00000000; mov.f32 %c5, 0f00000000; mov.f32 %c6, 0f00000000; mov.f32 %c7, 0f00000000;
    mov.u64 %ptr, %sm_q;
    cvt.u64.u32 %tmp64, %warp; mul.lo.u64 %tmp64, %tmp64, 4352; add.u64 %ptr2, %sm_kv, %tmp64;
    mov.u32 %d, 0;
L_fa16_qk_d:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa16_qk_skip;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%ptr], %ld_136;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%ptr2], %ld_136;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7};
    add.u64 %ptr, %ptr, 32;
    add.u64 %ptr2, %ptr2, 32;
    add.u32 %d, %d, 16;
    bra L_fa16_qk_d;
L_fa16_qk_skip:
    bar.sync 0;
    setp.lt.u32 %p_d, %warp, 2;
    @!%p_d bra L_fa16_qk_stored;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 6;
    add.u64 %ptr, %sm_kv, %tmp64;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%ptr], {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, %ld_32;
L_fa16_qk_stored:
    bar.sync 0;

    // 2c. Online Softmax + Causal Mask + Vectorized Rescale smem_o (4 warps x 4 rows)
    mov.u32 %ri, 0;
L_fa16_sm_row:
    setp.lt.u32 %p_sm_ri, %ri, 4;
    @!%p_sm_ri bra L_fa16_sm_done;
    shl.b32 %r, %warp, 2;
    add.u32 %r, %r, %ri;
    add.u32 %q_pos, %start_pos, %q_base_row;
    add.u32 %q_pos, %q_pos, %r;
    add.u32 %k_pos, %kv_t, %lane;
    setp.le.u32 %p_kvalid, %k_pos, %q_pos;
    setp.lt.and.u32 %p_kvalid, %k_pos, %max_attend, %p_kvalid;
    setp.lt.and.u32 %p_kvalid, %r, %max_q_valid, %p_kvalid;

    shl.b32 %t_u32, %r, 5;
    add.u32 %t_u32, %t_u32, %lane;
    cvt.u64.u32 %tmp64, %t_u32;
    shl.b64 %tmp64_2, %tmp64, 2;
    add.u64 %ptr, %sm_kv, %tmp64_2;
    mov.f32 %s_val, 0ff1800000;
    @%p_kvalid ld.shared.f32 %s_val, [%ptr];
    @%p_kvalid mul.f32 %s_val, %s_val, %scale;

    mov.f32 %m_tile, %s_val;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;

    cvt.u64.u32 %tmp64_2, %r;
    shl.b64 %tmp64_2, %tmp64_2, 2;
    add.u64 %ptr, %sm_m, %tmp64_2; ld.shared.f32 %m_old, [%ptr];
    add.u64 %ptr2, %sm_l, %tmp64_2; ld.shared.f32 %l_old, [%ptr2];
    max.f32 %m_new, %m_old, %m_tile;

    setp.gt.f32 %p_lpos, %l_old, 0f00000000;
    mov.f32 %alpha, 0f00000000;
    @%p_lpos sub.f32 %diff, %m_old, %m_new;
    @%p_lpos mul.f32 %diff, %diff, 0f3fb8aa3b;
    @%p_lpos ex2.approx.f32 %alpha, %diff;

    mov.f32 %p_val, 0f00000000;
    @%p_kvalid sub.f32 %diff, %s_val, %m_new;
    @%p_kvalid mul.f32 %diff, %diff, 0f3fb8aa3b;
    @%p_kvalid ex2.approx.f32 %p_val, %diff;

    cvt.rn.f16.f32 %h0, %p_val;
    shl.b64 %tmp64, %tmp64, 1;
    add.u64 %gptr, %sm_p, %tmp64;
    st.shared.b16 [%gptr], %h0;

    mov.f32 %l_tile, %p_val;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;

    fma.rn.f32 %l_new, %l_old, %alpha, %l_tile;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%ptr], %m_new;
    @%p_l0 st.shared.f32 [%ptr2], %l_new;

    setp.ne.and.f32 %p_rescale, %alpha, 0f3f800000, %p_lpos;
    and.pred %p_vc, %p_rescale, %p_c;
    @%p_vc shl.b32 %t_u32, %r, 7;
    @%p_vc add.u32 %t_u32, %t_u32, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc shl.b64 %tmp64, %tmp64, 2;
    @%p_vc add.u64 %ptr, %sm_o, %tmp64;
    @%p_vc ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%ptr];
    @%p_vc mul.f32 %f0, %f0, %alpha;
    @%p_vc mul.f32 %f1, %f1, %alpha;
    @%p_vc mul.f32 %f2, %f2, %alpha;
    @%p_vc mul.f32 %f3, %f3, %alpha;
    @%p_vc st.shared.v4.f32 [%ptr], {%f0, %f1, %f2, %f3};

    add.u32 %ri, %ri, 1;
    bra L_fa16_sm_row;
L_fa16_sm_done:
    bar.sync 0;

    // 2d. Vectorized load V[kv_t..+32, 0..hd] -> smem_kv
    mov.u32 %r, %warp;
L_fa16_lv_row:
    setp.lt.u32 %p_r, %r, 32;
    @!%p_r bra L_fa16_lv_done;
    add.u32 %k_row, %kv_t, %r;
    setp.lt.u32 %p_valid, %k_row, %max_attend;
    and.pred %p_vc, %p_valid, %p_c;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
    @%p_vc mad.lo.u32 %kv_off, %k_row, %pos_stride, %kv_base_h;
    @%p_vc add.u32 %t_u32, %kv_off, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc shl.b64 %tmp64, %tmp64, 1;
    @%p_vc add.u64 %gptr, %v_base, %tmp64;
    @%p_vc ld.global.v2.b32 {%pk0, %pk1}, [%gptr];
    @%p_c mad.lo.u32 %t_u32, %r, 136, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %sm_kv, %tmp64;
    @%p_c st.shared.v2.b32 [%ptr], {%pk0, %pk1};
    add.u32 %r, %r, 4;
    bra L_fa16_lv_row;
L_fa16_lv_done:
    bar.sync 0;

    // 2e. O[16xhd] += P[16x32] * V[32xhd] with 4 warps across d (step 64)
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_p], %ld_32;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7}, [%sm_p + 32], %ld_32;

    shl.b32 %d, %warp, 4;
L_fa16_pv_d:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_fa16_pv_done;
    cvt.u64.u32 %tmp64, %d;
    shl.b64 %tmp64_2, %tmp64, 2;
    add.u64 %gptr, %sm_o, %tmp64_2;
    wmma.load.c.sync.aligned.row.m16n16k16.shared.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, [%gptr], %ld_128;

    shl.b64 %tmp64, %tmp64, 1;
    add.u64 %ptr2, %sm_kv, %tmp64;
    wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%ptr2], %ld_136;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7};

    wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%ptr2 + 4352], %ld_136;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, {%pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7};

    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%gptr], {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, %ld_128;
    add.u32 %d, %d, 64;
    bra L_fa16_pv_d;
L_fa16_pv_done:
    bar.sync 0;

    add.u32 %kv_t, %kv_t, 32;
    bra L_fa16_kvt_loop;

    // 3. Vectorized Epilogue: O / l -> global F32 output
L_fa16_epilogue:
    mov.u32 %r, %warp;
L_fa16_ep_row:
    setp.lt.u32 %p_r, %r, %max_q_valid;
    @!%p_r ret;
    cvt.u64.u32 %tmp64, %r;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64;
    ld.shared.f32 %l_old, [%ptr];
    setp.gt.f32 %p_lpos, %l_old, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_old;

    @%p_c shl.b32 %t_u32, %r, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%ptr];
    @%p_c mul.f32 %f0, %f0, %inv_l;
    @%p_c mul.f32 %f1, %f1, %inv_l;
    @%p_c mul.f32 %f2, %f2, %inv_l;
    @%p_c mul.f32 %f3, %f3, %inv_l;
    @%p_c add.u32 %q_row, %q_base_row, %r;
    @%p_c mad.lo.u32 %qh_idx, %q_row, %n_heads, %h;
    @%p_c mad.lo.u32 %t_u32, %qh_idx, %hd, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %gptr, %out_base, %tmp64;
    @%p_c st.global.v4.f32 [%gptr], {%f0, %f1, %f2, %f3};
    add.u32 %r, %r, 4;
    bra L_fa16_ep_row;
}

// FlashAttention-2 Tensor Core WMMA Prefill (Q8_0 KV-Cache, Br=16, Bc=32, 2 warps, 21.8 KB smem = 4 CTAs/SM).
// Uses 4-byte coalesced Q8_0 loads (`ld.global.u32` + `bfe.s32` -> `st.shared.v2.b32`) for 6x fewer KV memory ops.
.visible .entry cipanion_flash_attn_prefill_tc_q8(
    .param .u64 param_q,
    .param .u64 param_kq,
    .param .u64 param_ks,
    .param .u64 param_vq,
    .param .u64 param_vs,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .f32 param_scale
)
{
    .shared .align 16 .b8 smem_q[4352];
    .shared .align 16 .b8 smem_kv[8704];
    .shared .align 16 .b8 smem_o[8192];
    .shared .align 16 .b8 smem_p[1024];
    .shared .align 4 .f32 smem_m[16];
    .shared .align 4 .f32 smem_l[16];

    .reg .pred %p_oob, %p_r, %p_c, %p_valid, %p_vc, %p_kvt, %p_d, %p_sm_ri, %p_kvalid, %p_lpos, %p_rescale, %p_l0, %p_init;
    .reg .u32 %h, %qb, %q_base_row, %r_tid, %warp, %lane;
    .reg .u32 %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %max_q_valid, %max_attend;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %r, %c4, %ri, %q_row, %k_row, %kv_t, %d;
    .reg .u32 %q_pos, %k_pos, %qh_idx, %kv_off, %ld_136, %ld_128, %ld_32, %t_u32, %blk_off, %q4;
    .reg .s32 %qi0, %qi1, %qi2, %qi3;
    .reg .b16 %h0, %h1, %h2, %h3, %sh_val;
    .reg .b32 %pk0, %pk1, %f_b, %shfl_b;
    .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;
    .reg .b32 %pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7;
    .reg .b32 %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7;
    .reg .f32 %c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7;
    .reg .f32 %f0, %f1, %f2, %f3;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %out_base;
    .reg .u64 %sm_q, %sm_kv, %sm_o, %sm_p, %sm_m, %sm_l;
    .reg .u64 %ptr, %ptr2, %gptr, %tmp64, %tmp64_2;
    .reg .f32 %scale, %sc, %s_val, %m_tile, %shfl_v, %m_old, %l_old, %m_new, %diff, %alpha, %p_val, %l_tile, %l_new, %inv_l;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %kq_base, [param_kq];
    ld.param.u64 %ks_base, [param_ks];
    ld.param.u64 %vq_base, [param_vq];
    ld.param.u64 %vs_base, [param_vs];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %qb, %ctaid.y;
    shl.b32 %q_base_row, %qb, 4;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %q_base_row, %batch_size;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    sub.u32 %max_q_valid, %batch_size, %q_base_row;
    min.u32 %max_q_valid, %max_q_valid, 16;
    add.u32 %max_attend, %start_pos, %q_base_row;
    add.u32 %max_attend, %max_attend, %max_q_valid;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_q, smem_q;
    mov.u64 %sm_kv, smem_kv;
    mov.u64 %sm_o, smem_o;
    mov.u64 %sm_p, smem_p;
    mov.u64 %sm_m, smem_m;
    mov.u64 %sm_l, smem_l;
    mov.u32 %ld_136, 136;
    mov.u32 %ld_128, 128;
    mov.u32 %ld_32, 32;

    // 1. Initialize m/l & vectorized load Q -> smem_q & zero smem_o
    setp.lt.u32 %p_init, %r_tid, 16;
    @%p_init cvt.u64.u32 %tmp64, %r_tid;
    @%p_init shl.b64 %tmp64, %tmp64, 2;
    @%p_init add.u64 %ptr, %sm_m, %tmp64;
    @%p_init st.shared.f32 [%ptr], 0ff1800000;
    @%p_init add.u64 %ptr, %sm_l, %tmp64;
    @%p_init st.shared.f32 [%ptr], 0f00000000;

    mov.u32 %r, %warp;
L_faq8t_q_row:
    setp.lt.u32 %p_r, %r, 16;
    @!%p_r bra L_faq8t_q_done;
    add.u32 %q_row, %q_base_row, %r;
    setp.lt.u32 %p_valid, %q_row, %batch_size;
    and.pred %p_vc, %p_valid, %p_c;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
    @%p_vc mad.lo.u32 %qh_idx, %q_row, %n_heads, %h;
    @%p_vc mad.lo.u32 %t_u32, %qh_idx, %hd, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc shl.b64 %tmp64, %tmp64, 2;
    @%p_vc add.u64 %gptr, %q_base, %tmp64;
    @%p_vc ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%gptr];
    @%p_vc cvt.rn.f16.f32 %h0, %f0;
    @%p_vc cvt.rn.f16.f32 %h1, %f1;
    @%p_vc cvt.rn.f16.f32 %h2, %f2;
    @%p_vc cvt.rn.f16.f32 %h3, %f3;
    @%p_vc mov.b32 %pk0, {%h0, %h1};
    @%p_vc mov.b32 %pk1, {%h2, %h3};
    @%p_c mad.lo.u32 %t_u32, %r, 136, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %sm_q, %tmp64;
    @%p_c st.shared.v2.b32 [%ptr], {%pk0, %pk1};
    @%p_c shl.b32 %t_u32, %r, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c mov.f32 %f0, 0f00000000;
    @%p_c st.shared.v4.f32 [%ptr], {%f0, %f0, %f0, %f0};
    add.u32 %r, %r, 4;
    bra L_faq8t_q_row;
L_faq8t_q_done:
    bar.sync 0;

    // 2. Tile loop over KV positions
    mov.u32 %kv_t, 0;
L_faq8t_kvt_loop:
    setp.lt.u32 %p_kvt, %kv_t, %max_attend;
    @!%p_kvt bra L_faq8t_epilogue;

    // 2a. 4-wide vectorized Q8_0 dequant K[kv_t..+32, 0..hd] -> smem_kv (4 warps x 8 rows)
    mov.u32 %r, %warp;
L_faq8t_lk_row:
    setp.lt.u32 %p_r, %r, 32;
    @!%p_r bra L_faq8t_lk_done;
    add.u32 %k_row, %kv_t, %r;
    setp.lt.u32 %p_valid, %k_row, %max_attend;
    and.pred %p_vc, %p_valid, %p_c;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
    @%p_vc mad.lo.u32 %kv_off, %k_row, %pos_stride, %kv_base_h;
    @%p_vc add.u32 %t_u32, %kv_off, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc add.u64 %gptr, %kq_base, %tmp64;
    @%p_vc ld.global.u32 %q4, [%gptr];
    @%p_vc shr.u32 %blk_off, %t_u32, 5;
    @%p_vc cvt.u64.u32 %tmp64_2, %blk_off;
    @%p_vc shl.b64 %tmp64_2, %tmp64_2, 1;
    @%p_vc add.u64 %gptr, %ks_base, %tmp64_2;
    @%p_vc ld.global.b16 %sh_val, [%gptr];
    @%p_vc cvt.f32.f16 %sc, %sh_val;
    @%p_vc bfe.s32 %qi0, %q4, 0, 8;
    @%p_vc bfe.s32 %qi1, %q4, 8, 8;
    @%p_vc bfe.s32 %qi2, %q4, 16, 8;
    @%p_vc bfe.s32 %qi3, %q4, 24, 8;
    @%p_vc cvt.rn.f32.s32 %f0, %qi0;
    @%p_vc cvt.rn.f32.s32 %f1, %qi1;
    @%p_vc cvt.rn.f32.s32 %f2, %qi2;
    @%p_vc cvt.rn.f32.s32 %f3, %qi3;
    @%p_vc mul.f32 %f0, %f0, %sc;
    @%p_vc mul.f32 %f1, %f1, %sc;
    @%p_vc mul.f32 %f2, %f2, %sc;
    @%p_vc mul.f32 %f3, %f3, %sc;
    @%p_vc cvt.rn.f16.f32 %h0, %f0;
    @%p_vc cvt.rn.f16.f32 %h1, %f1;
    @%p_vc cvt.rn.f16.f32 %h2, %f2;
    @%p_vc cvt.rn.f16.f32 %h3, %f3;
    @%p_vc mov.b32 %pk0, {%h0, %h1};
    @%p_vc mov.b32 %pk1, {%h2, %h3};
    @%p_c mad.lo.u32 %t_u32, %r, 136, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %sm_kv, %tmp64;
    @%p_c st.shared.v2.b32 [%ptr], {%pk0, %pk1};
    add.u32 %r, %r, 4;
    bra L_faq8t_lk_row;
L_faq8t_lk_done:
    bar.sync 0;

    // 2b. S[16x32] = Q * K^T (warps 0,1)
    setp.lt.u32 %p_d, %warp, 2;
    @!%p_d bra L_faq8t_qk_skip;
    mov.f32 %c0, 0f00000000; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;
    mov.f32 %c4f, 0f00000000; mov.f32 %c5, 0f00000000; mov.f32 %c6, 0f00000000; mov.f32 %c7, 0f00000000;
    mov.u64 %ptr, %sm_q;
    cvt.u64.u32 %tmp64, %warp; mul.lo.u64 %tmp64, %tmp64, 4352; add.u64 %ptr2, %sm_kv, %tmp64;
    mov.u32 %d, 0;
L_faq8t_qk_d:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_faq8t_qk_skip;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%ptr], %ld_136;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%ptr2], %ld_136;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7};
    add.u64 %ptr, %ptr, 32;
    add.u64 %ptr2, %ptr2, 32;
    add.u32 %d, %d, 16;
    bra L_faq8t_qk_d;
L_faq8t_qk_skip:
    bar.sync 0;
    setp.lt.u32 %p_d, %warp, 2;
    @!%p_d bra L_faq8t_qk_stored;
    cvt.u64.u32 %tmp64, %warp;
    shl.b64 %tmp64, %tmp64, 6;
    add.u64 %ptr, %sm_kv, %tmp64;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%ptr], {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, %ld_32;
L_faq8t_qk_stored:
    bar.sync 0;

    // 2c. Online Softmax + Causal Mask + Vectorized Rescale smem_o (4 warps x 4 rows)
    mov.u32 %ri, 0;
L_faq8t_sm_row:
    setp.lt.u32 %p_sm_ri, %ri, 4;
    @!%p_sm_ri bra L_faq8t_sm_done;
    shl.b32 %r, %warp, 2;
    add.u32 %r, %r, %ri;
    add.u32 %q_pos, %start_pos, %q_base_row;
    add.u32 %q_pos, %q_pos, %r;
    add.u32 %k_pos, %kv_t, %lane;
    setp.le.u32 %p_kvalid, %k_pos, %q_pos;
    setp.lt.and.u32 %p_kvalid, %k_pos, %max_attend, %p_kvalid;
    setp.lt.and.u32 %p_kvalid, %r, %max_q_valid, %p_kvalid;

    shl.b32 %t_u32, %r, 5;
    add.u32 %t_u32, %t_u32, %lane;
    cvt.u64.u32 %tmp64, %t_u32;
    shl.b64 %tmp64_2, %tmp64, 2;
    add.u64 %ptr, %sm_kv, %tmp64_2;
    mov.f32 %s_val, 0ff1800000;
    @%p_kvalid ld.shared.f32 %s_val, [%ptr];
    @%p_kvalid mul.f32 %s_val, %s_val, %scale;

    mov.f32 %m_tile, %s_val;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;
    mov.b32 %f_b, %m_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %m_tile, %m_tile, %shfl_v;

    cvt.u64.u32 %tmp64_2, %r;
    shl.b64 %tmp64_2, %tmp64_2, 2;
    add.u64 %ptr, %sm_m, %tmp64_2; ld.shared.f32 %m_old, [%ptr];
    add.u64 %ptr2, %sm_l, %tmp64_2; ld.shared.f32 %l_old, [%ptr2];
    max.f32 %m_new, %m_old, %m_tile;

    setp.gt.f32 %p_lpos, %l_old, 0f00000000;
    mov.f32 %alpha, 0f00000000;
    @%p_lpos sub.f32 %diff, %m_old, %m_new;
    @%p_lpos mul.f32 %diff, %diff, 0f3fb8aa3b;
    @%p_lpos ex2.approx.f32 %alpha, %diff;

    mov.f32 %p_val, 0f00000000;
    @%p_kvalid sub.f32 %diff, %s_val, %m_new;
    @%p_kvalid mul.f32 %diff, %diff, 0f3fb8aa3b;
    @%p_kvalid ex2.approx.f32 %p_val, %diff;

    cvt.rn.f16.f32 %h0, %p_val;
    shl.b64 %tmp64, %tmp64, 1;
    add.u64 %gptr, %sm_p, %tmp64;
    st.shared.b16 [%gptr], %h0;

    mov.f32 %l_tile, %p_val;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;
    mov.b32 %f_b, %l_tile; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %l_tile, %l_tile, %shfl_v;

    fma.rn.f32 %l_new, %l_old, %alpha, %l_tile;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%ptr], %m_new;
    @%p_l0 st.shared.f32 [%ptr2], %l_new;

    setp.ne.and.f32 %p_rescale, %alpha, 0f3f800000, %p_lpos;
    and.pred %p_vc, %p_rescale, %p_c;
    @%p_vc shl.b32 %t_u32, %r, 7;
    @%p_vc add.u32 %t_u32, %t_u32, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc shl.b64 %tmp64, %tmp64, 2;
    @%p_vc add.u64 %ptr, %sm_o, %tmp64;
    @%p_vc ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%ptr];
    @%p_vc mul.f32 %f0, %f0, %alpha;
    @%p_vc mul.f32 %f1, %f1, %alpha;
    @%p_vc mul.f32 %f2, %f2, %alpha;
    @%p_vc mul.f32 %f3, %f3, %alpha;
    @%p_vc st.shared.v4.f32 [%ptr], {%f0, %f1, %f2, %f3};

    add.u32 %ri, %ri, 1;
    bra L_faq8t_sm_row;
L_faq8t_sm_done:
    bar.sync 0;

    // 2d. 4-wide vectorized Q8_0 dequant V[kv_t..+32, 0..hd] -> smem_kv (F16)
    mov.u32 %r, %warp;
L_faq8t_lv_row:
    setp.lt.u32 %p_r, %r, 32;
    @!%p_r bra L_faq8t_lv_done;
    add.u32 %k_row, %kv_t, %r;
    setp.lt.u32 %p_valid, %k_row, %max_attend;
    and.pred %p_vc, %p_valid, %p_c;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
    @%p_vc mad.lo.u32 %kv_off, %k_row, %pos_stride, %kv_base_h;
    @%p_vc add.u32 %t_u32, %kv_off, %c4;
    @%p_vc cvt.u64.u32 %tmp64, %t_u32;
    @%p_vc add.u64 %gptr, %vq_base, %tmp64;
    @%p_vc ld.global.u32 %q4, [%gptr];
    @%p_vc shr.u32 %blk_off, %t_u32, 5;
    @%p_vc cvt.u64.u32 %tmp64_2, %blk_off;
    @%p_vc shl.b64 %tmp64_2, %tmp64_2, 1;
    @%p_vc add.u64 %gptr, %vs_base, %tmp64_2;
    @%p_vc ld.global.b16 %sh_val, [%gptr];
    @%p_vc cvt.f32.f16 %sc, %sh_val;
    @%p_vc bfe.s32 %qi0, %q4, 0, 8;
    @%p_vc bfe.s32 %qi1, %q4, 8, 8;
    @%p_vc bfe.s32 %qi2, %q4, 16, 8;
    @%p_vc bfe.s32 %qi3, %q4, 24, 8;
    @%p_vc cvt.rn.f32.s32 %f0, %qi0;
    @%p_vc cvt.rn.f32.s32 %f1, %qi1;
    @%p_vc cvt.rn.f32.s32 %f2, %qi2;
    @%p_vc cvt.rn.f32.s32 %f3, %qi3;
    @%p_vc mul.f32 %f0, %f0, %sc;
    @%p_vc mul.f32 %f1, %f1, %sc;
    @%p_vc mul.f32 %f2, %f2, %sc;
    @%p_vc mul.f32 %f3, %f3, %sc;
    @%p_vc cvt.rn.f16.f32 %h0, %f0;
    @%p_vc cvt.rn.f16.f32 %h1, %f1;
    @%p_vc cvt.rn.f16.f32 %h2, %f2;
    @%p_vc cvt.rn.f16.f32 %h3, %f3;
    @%p_vc mov.b32 %pk0, {%h0, %h1};
    @%p_vc mov.b32 %pk1, {%h2, %h3};
    @%p_c mad.lo.u32 %t_u32, %r, 136, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %sm_kv, %tmp64;
    @%p_c st.shared.v2.b32 [%ptr], {%pk0, %pk1};
    add.u32 %r, %r, 4;
    bra L_faq8t_lv_row;
L_faq8t_lv_done:
    bar.sync 0;

    // 2e. O[16xhd] += P[16x32] * V[32xhd] with 4 warps across d (step 64)
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, [%sm_p], %ld_32;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7}, [%sm_p + 32], %ld_32;

    shl.b32 %d, %warp, 4;
L_faq8t_pv_d:
    setp.lt.u32 %p_d, %d, %hd;
    @!%p_d bra L_faq8t_pv_done;
    cvt.u64.u32 %tmp64, %d;
    shl.b64 %tmp64_2, %tmp64, 2;
    add.u64 %gptr, %sm_o, %tmp64_2;
    wmma.load.c.sync.aligned.row.m16n16k16.shared.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, [%gptr], %ld_128;

    shl.b64 %tmp64, %tmp64, 1;
    add.u64 %ptr2, %sm_kv, %tmp64;
    wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%ptr2], %ld_136;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, {%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7};

    wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, [%ptr2 + 4352], %ld_136;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, {%pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7}, {%b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7}, {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7};

    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%gptr], {%c0, %c1, %c2, %c3, %c4f, %c5, %c6, %c7}, %ld_128;
    add.u32 %d, %d, 64;
    bra L_faq8t_pv_d;
L_faq8t_pv_done:
    bar.sync 0;

    add.u32 %kv_t, %kv_t, 32;
    bra L_faq8t_kvt_loop;

    // 3. Vectorized Epilogue: O / l -> global F32 output
L_faq8t_epilogue:
    mov.u32 %r, %warp;
L_faq8t_ep_row:
    setp.lt.u32 %p_r, %r, %max_q_valid;
    @!%p_r ret;
    cvt.u64.u32 %tmp64, %r;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64;
    ld.shared.f32 %l_old, [%ptr];
    setp.gt.f32 %p_lpos, %l_old, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_old;

    @%p_c shl.b32 %t_u32, %r, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%ptr];
    @%p_c mul.f32 %f0, %f0, %inv_l;
    @%p_c mul.f32 %f1, %f1, %inv_l;
    @%p_c mul.f32 %f2, %f2, %inv_l;
    @%p_c mul.f32 %f3, %f3, %inv_l;
    @%p_c add.u32 %q_row, %q_base_row, %r;
    @%p_c mad.lo.u32 %qh_idx, %q_row, %n_heads, %h;
    @%p_c mad.lo.u32 %t_u32, %qh_idx, %hd, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %gptr, %out_base, %tmp64;
    @%p_c st.global.v4.f32 [%gptr], {%f0, %f1, %f2, %f3};
    add.u32 %r, %r, 4;
    bra L_faq8t_ep_row;
}

// Quantizes F32 activation vector x[0..n_blocks*32] into compact Q8_1 blocks (36 bytes/block:
// f16 d at +0, f16 s=d*sum(q) at +2, 32x s8 qs at +4). 4 warps = 4 blocks per CTA.
.visible .entry cipanion_quantize_f32_to_q8_1(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_n_blocks
)
{
    .reg .pred %p_oob, %p_nz, %p_l0;
    .reg .u32 %r_tid, %warp, %lane, %blk, %n_blocks, %idx, %shfl_b, %f_b;
    .reg .s32 %qi, %qsum, %shfl_s;
    .reg .b16 %dh, %sh;
    .reg .u64 %src, %dst, %off64, %ptr;
    .reg .f32 %val, %amax, %shfl_v, %d, %inv_d, %qf, %fsum, %s;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %n_blocks, [param_n_blocks];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %blk, %ctaid.x;
    mad.lo.u32 %blk, %blk, 4, %warp;
    setp.ge.u32 %p_oob, %blk, %n_blocks;
    @%p_oob ret;

    shl.b32 %idx, %blk, 5;
    add.u32 %idx, %idx, %lane;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %src, %off64;
    ld.global.f32 %val, [%ptr];

    abs.f32 %amax, %val;
    mov.b32 %f_b, %amax; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %amax, %amax, %shfl_v;
    mov.b32 %f_b, %amax; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %amax, %amax, %shfl_v;
    mov.b32 %f_b, %amax; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %amax, %amax, %shfl_v;
    mov.b32 %f_b, %amax; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %amax, %amax, %shfl_v;
    mov.b32 %f_b, %amax; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %amax, %amax, %shfl_v;

    setp.gt.f32 %p_nz, %amax, 0f00000000;
    mov.f32 %d, 0f00000000;
    mov.f32 %inv_d, 0f00000000;
    @%p_nz div.approx.f32 %d, %amax, 0f42fe0000;
    @%p_nz div.approx.f32 %inv_d, 0f42fe0000, %amax;

    mul.f32 %qf, %val, %inv_d;
    cvt.rni.s32.f32 %qi, %qf;
    max.s32 %qi, %qi, -127;
    min.s32 %qi, %qi, 127;

    cvt.u64.u32 %off64, %blk;
    mul.lo.u64 %off64, %off64, 36;
    add.u64 %ptr, %dst, %off64;
    cvt.u64.u32 %off64, %lane;
    add.u64 %off64, %ptr, %off64;
    st.global.s8 [%off64 + 4], %qi;

    mov.s32 %qsum, %qi;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.rn.f32.s32 %fsum, %qsum;
    mul.f32 %s, %d, %fsum;
    cvt.rn.f16.f32 %dh, %d;
    cvt.rn.f16.f32 %sh, %s;
    st.global.b16 [%ptr], %dh;
    st.global.b16 [%ptr + 2], %sh;
    ret;
}

// Hardware dp4a.u32.s32 Q4_K x Q8_1 decode matvec (8 lanes/superblock = 4 superblocks/warp, 4 rows/CTA).
// Coalesced 32-bit weight/activation loads with 4x fewer instructions than scalar FP32 dequantization.
.visible .entry cipanion_matvec_q4_k_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_sub0, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp_u32, %q4, %qlo, %qhi, %acc_b, %shfl_b;
    .reg .s32 %xlo, %xhi, %dot_lo, %dot_hi;
    .reg .b16 %d_h, %dm_h, %dxh, %sxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %qs_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %dmin, %d1, %min1, %d2, %min2, %dx0, %dx1, %sx0, %sx1, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %grp, %lane_id, 3;
    and.b32 %sub, %lane_id, 7;
    shl.b32 %sub4, %sub, 2;
    setp.eq.u32 %p_sub0, %sub, 0;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 144;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_q4kd_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4kd_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 144;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    mul.lo.u64 %xb_ptr, %tmp64, 288;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;
    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;

    ld.global.b16 %d_h, [%blk_ptr];       cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 2];  cvt.f32.f16 %dmin, %dm_h;
    ld.global.u32 %u0, [%blk_ptr + 4];
    ld.global.u32 %u1, [%blk_ptr + 8];
    ld.global.u32 %u2, [%blk_ptr + 12];
    add.u64 %qs_ptr, %blk_ptr, 16;
    add.u64 %qs_ptr, %qs_ptr, %sub4_64;

    // Chunk 0 (sub-blocks 0, 1)
    and.b32 %sc1, %u0, 63; and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u32 %q4, [%qs_ptr];
    and.b32 %qlo, %q4, 0x0f0f0f0f;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f;
    ld.global.s32 %xlo, [%xqs_ptr];
    ld.global.s32 %xhi, [%xqs_ptr + 36];
    dp4a.u32.s32 %dot_lo, %qlo, %xlo, 0;
    dp4a.u32.s32 %dot_hi, %qhi, %xhi, 0;
    ld.global.b16 %dxh, [%xb_ptr];      cvt.f32.f16 %dx0, %dxh;
    ld.global.b16 %dxh, [%xb_ptr + 36]; cvt.f32.f16 %dx1, %dxh;
    cvt.rn.f32.s32 %fdot, %dot_lo; mul.f32 %tmpf, %d1, %dx0; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    cvt.rn.f32.s32 %fdot, %dot_hi; mul.f32 %tmpf, %d2, %dx1; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 2];  @%p_sub0 cvt.f32.f16 %sx0, %sxh; @%p_sub0 neg.f32 %sx0, %sx0; @%p_sub0 fma.rn.f32 %acc, %min1, %sx0, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 38]; @%p_sub0 cvt.f32.f16 %sx1, %sxh; @%p_sub0 neg.f32 %sx1, %sx1; @%p_sub0 fma.rn.f32 %acc, %min2, %sx1, %acc;

    // Chunk 1 (sub-blocks 2, 3)
    shr.b32 %sc1, %u0, 16; and.b32 %sc1, %sc1, 63;
    shr.b32 %m1, %u1, 16; and.b32 %m1, %m1, 63;
    shr.b32 %sc2, %u0, 24; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 24; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u32 %q4, [%qs_ptr + 32];
    and.b32 %qlo, %q4, 0x0f0f0f0f;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f;
    ld.global.s32 %xlo, [%xqs_ptr + 72];
    ld.global.s32 %xhi, [%xqs_ptr + 108];
    dp4a.u32.s32 %dot_lo, %qlo, %xlo, 0;
    dp4a.u32.s32 %dot_hi, %qhi, %xhi, 0;
    ld.global.b16 %dxh, [%xb_ptr + 72];  cvt.f32.f16 %dx0, %dxh;
    ld.global.b16 %dxh, [%xb_ptr + 108]; cvt.f32.f16 %dx1, %dxh;
    cvt.rn.f32.s32 %fdot, %dot_lo; mul.f32 %tmpf, %d1, %dx0; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    cvt.rn.f32.s32 %fdot, %dot_hi; mul.f32 %tmpf, %d2, %dx1; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 74];  @%p_sub0 cvt.f32.f16 %sx0, %sxh; @%p_sub0 neg.f32 %sx0, %sx0; @%p_sub0 fma.rn.f32 %acc, %min1, %sx0, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 110]; @%p_sub0 cvt.f32.f16 %sx1, %sxh; @%p_sub0 neg.f32 %sx1, %sx1; @%p_sub0 fma.rn.f32 %acc, %min2, %sx1, %acc;

    // Chunk 2 (sub-blocks 4, 5)
    and.b32 %sc1, %u2, 15; shr.b32 %tmp_u32, %u0, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 4; and.b32 %m1, %m1, 15; shr.b32 %tmp_u32, %u1, 6; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 8; and.b32 %sc2, %sc2, 15; shr.b32 %tmp_u32, %u0, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 12; and.b32 %m2, %m2, 15; shr.b32 %tmp_u32, %u1, 14; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u32 %q4, [%qs_ptr + 64];
    and.b32 %qlo, %q4, 0x0f0f0f0f;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f;
    ld.global.s32 %xlo, [%xqs_ptr + 144];
    ld.global.s32 %xhi, [%xqs_ptr + 180];
    dp4a.u32.s32 %dot_lo, %qlo, %xlo, 0;
    dp4a.u32.s32 %dot_hi, %qhi, %xhi, 0;
    ld.global.b16 %dxh, [%xb_ptr + 144]; cvt.f32.f16 %dx0, %dxh;
    ld.global.b16 %dxh, [%xb_ptr + 180]; cvt.f32.f16 %dx1, %dxh;
    cvt.rn.f32.s32 %fdot, %dot_lo; mul.f32 %tmpf, %d1, %dx0; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    cvt.rn.f32.s32 %fdot, %dot_hi; mul.f32 %tmpf, %d2, %dx1; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 146]; @%p_sub0 cvt.f32.f16 %sx0, %sxh; @%p_sub0 neg.f32 %sx0, %sx0; @%p_sub0 fma.rn.f32 %acc, %min1, %sx0, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 182]; @%p_sub0 cvt.f32.f16 %sx1, %sxh; @%p_sub0 neg.f32 %sx1, %sx1; @%p_sub0 fma.rn.f32 %acc, %min2, %sx1, %acc;

    // Chunk 3 (sub-blocks 6, 7)
    shr.b32 %sc1, %u2, 16; and.b32 %sc1, %sc1, 15; shr.b32 %tmp_u32, %u0, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc1, %sc1, %tmp_u32;
    shr.b32 %m1, %u2, 20; and.b32 %m1, %m1, 15; shr.b32 %tmp_u32, %u1, 22; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m1, %m1, %tmp_u32;
    shr.b32 %sc2, %u2, 24; and.b32 %sc2, %sc2, 15; shr.b32 %tmp_u32, %u0, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %sc2, %sc2, %tmp_u32;
    shr.b32 %m2, %u2, 28; and.b32 %m2, %m2, 15; shr.b32 %tmp_u32, %u1, 30; and.b32 %tmp_u32, %tmp_u32, 3; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %m2, %m2, %tmp_u32;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u32 %q4, [%qs_ptr + 96];
    and.b32 %qlo, %q4, 0x0f0f0f0f;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f;
    ld.global.s32 %xlo, [%xqs_ptr + 216];
    ld.global.s32 %xhi, [%xqs_ptr + 252];
    dp4a.u32.s32 %dot_lo, %qlo, %xlo, 0;
    dp4a.u32.s32 %dot_hi, %qhi, %xhi, 0;
    ld.global.b16 %dxh, [%xb_ptr + 216]; cvt.f32.f16 %dx0, %dxh;
    ld.global.b16 %dxh, [%xb_ptr + 252]; cvt.f32.f16 %dx1, %dxh;
    cvt.rn.f32.s32 %fdot, %dot_lo; mul.f32 %tmpf, %d1, %dx0; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    cvt.rn.f32.s32 %fdot, %dot_hi; mul.f32 %tmpf, %d2, %dx1; fma.rn.f32 %acc, %tmpf, %fdot, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 218]; @%p_sub0 cvt.f32.f16 %sx0, %sxh; @%p_sub0 neg.f32 %sx0, %sx0; @%p_sub0 fma.rn.f32 %acc, %min1, %sx0, %acc;
    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 254]; @%p_sub0 cvt.f32.f16 %sx1, %sxh; @%p_sub0 neg.f32 %sx1, %sx1; @%p_sub0 fma.rn.f32 %acc, %min2, %sx1, %acc;

    add.u32 %blk, %blk, 4;
    bra L_q4kd_blk;

L_q4kd_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// Hardware dp4a.u32.s32 Q6_K x Q8_1 decode matvec (8 lanes/superblock = 4 superblocks/warp, 4 rows/CTA).
// Uses guaranteed 2-byte aligned u16 loads for 210-byte Q6_K blocks + zero-borrow dp4a (q*x - 32*sum(x)).
.visible .entry cipanion_matvec_q6_k_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_h_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %is_off, %row, %rows, %cols, %n_blocks, %blk, %half;
    .reg .u32 %lo16, %hi16, %ql0, %ql1, %qh, %q4, %tmp_u32, %ones, %acc_b, %shfl_b;
    .reg .s32 %s1, %s2, %s3, %s4, %x4, %dot, %xs;
    .reg .b16 %d_h, %dxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %ql_ptr, %qh_ptr, %sc_ptr, %xh_base, %xh_qs, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %blk_sum, %dx, %fdot, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mov.u32 %r_tid, %ntid.x;
    shr.u32 %r_tid, %r_tid, 5;
    mad.lo.u32 %row, %r_ctaid, %r_tid, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %grp, %lane_id, 3;
    and.b32 %sub, %lane_id, 7;
    shl.b32 %sub4, %sub, 2;
    shr.u32 %is_off, %sub, 2;
    mov.u32 %ones, 0x01010101;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 210;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_q6kd_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q6kd_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 210;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    ld.global.b16 %d_h, [%blk_ptr + 208];
    cvt.f32.f16 %d, %d_h;

    mov.f32 %blk_sum, 0f00000000;
    mov.u32 %half, 0;

L_q6kd_half:
    setp.lt.u32 %p_h_loop, %half, 2;
    @!%p_h_loop bra L_q6kd_accum;

    shl.b32 %tmp_u32, %half, 6; cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %ql_ptr, %blk_ptr, %tmp64; add.u64 %ql_ptr, %ql_ptr, %sub4_64;
    ld.global.u16 %lo16, [%ql_ptr];      ld.global.u16 %hi16, [%ql_ptr + 2];  shl.b32 %hi16, %hi16, 16; or.b32 %ql0, %lo16, %hi16;
    ld.global.u16 %lo16, [%ql_ptr + 32]; ld.global.u16 %hi16, [%ql_ptr + 34]; shl.b32 %hi16, %hi16, 16; or.b32 %ql1, %lo16, %hi16;

    shl.b32 %tmp_u32, %half, 5; add.u32 %tmp_u32, %tmp_u32, 128; cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qh_ptr, %blk_ptr, %tmp64; add.u64 %qh_ptr, %qh_ptr, %sub4_64;
    ld.global.u16 %lo16, [%qh_ptr];      ld.global.u16 %hi16, [%qh_ptr + 2];  shl.b32 %hi16, %hi16, 16; or.b32 %qh, %lo16, %hi16;

    shl.b32 %tmp_u32, %half, 3; add.u32 %tmp_u32, %tmp_u32, 192; add.u32 %tmp_u32, %tmp_u32, %is_off; cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %sc_ptr, %blk_ptr, %tmp64;
    ld.global.s8 %s1, [%sc_ptr];
    ld.global.s8 %s2, [%sc_ptr + 2];
    ld.global.s8 %s3, [%sc_ptr + 4];
    ld.global.s8 %s4, [%sc_ptr + 6];

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %xh_base, %tmp64, 288;
    cvt.u64.u32 %tmp64, %half;
    mul.lo.u64 %tmp64, %tmp64, 144;
    add.u64 %xh_base, %xh_base, %tmp64;
    add.u64 %xh_base, %xq8_base, %xh_base;
    add.u64 %xh_qs, %xh_base, 4;
    add.u64 %xh_qs, %xh_qs, %sub4_64;

    // Quarter 1
    and.b32 %q4, %ql0, 0x0f0f0f0f; and.b32 %tmp_u32, %qh, 0x03030303; shl.b32 %tmp_u32, %tmp_u32, 4; or.b32 %q4, %q4, %tmp_u32;
    ld.global.s32 %x4, [%xh_qs];
    dp4a.u32.s32 %dot, %q4, %x4, 0;
    dp4a.u32.s32 %xs, %ones, %x4, 0;
    mul.lo.s32 %xs, %xs, 32; sub.s32 %dot, %dot, %xs; mul.lo.s32 %dot, %dot, %s1;
    ld.global.b16 %dxh, [%xh_base]; cvt.f32.f16 %dx, %dxh; cvt.rn.f32.s32 %fdot, %dot;
    fma.rn.f32 %blk_sum, %fdot, %dx, %blk_sum;

    // Quarter 2
    and.b32 %q4, %ql1, 0x0f0f0f0f; and.b32 %tmp_u32, %qh, 0x0c0c0c0c; shl.b32 %tmp_u32, %tmp_u32, 2; or.b32 %q4, %q4, %tmp_u32;
    ld.global.s32 %x4, [%xh_qs + 36];
    dp4a.u32.s32 %dot, %q4, %x4, 0;
    dp4a.u32.s32 %xs, %ones, %x4, 0;
    mul.lo.s32 %xs, %xs, 32; sub.s32 %dot, %dot, %xs; mul.lo.s32 %dot, %dot, %s2;
    ld.global.b16 %dxh, [%xh_base + 36]; cvt.f32.f16 %dx, %dxh; cvt.rn.f32.s32 %fdot, %dot;
    fma.rn.f32 %blk_sum, %fdot, %dx, %blk_sum;

    // Quarter 3
    shr.b32 %q4, %ql0, 4; and.b32 %q4, %q4, 0x0f0f0f0f; and.b32 %tmp_u32, %qh, 0x30303030; or.b32 %q4, %q4, %tmp_u32;
    ld.global.s32 %x4, [%xh_qs + 72];
    dp4a.u32.s32 %dot, %q4, %x4, 0;
    dp4a.u32.s32 %xs, %ones, %x4, 0;
    mul.lo.s32 %xs, %xs, 32; sub.s32 %dot, %dot, %xs; mul.lo.s32 %dot, %dot, %s3;
    ld.global.b16 %dxh, [%xh_base + 72]; cvt.f32.f16 %dx, %dxh; cvt.rn.f32.s32 %fdot, %dot;
    fma.rn.f32 %blk_sum, %fdot, %dx, %blk_sum;

    // Quarter 4
    shr.b32 %q4, %ql1, 4; and.b32 %q4, %q4, 0x0f0f0f0f; and.b32 %tmp_u32, %qh, 0xc0c0c0c0; shr.b32 %tmp_u32, %tmp_u32, 2; or.b32 %q4, %q4, %tmp_u32;
    ld.global.s32 %x4, [%xh_qs + 108];
    dp4a.u32.s32 %dot, %q4, %x4, 0;
    dp4a.u32.s32 %xs, %ones, %x4, 0;
    mul.lo.s32 %xs, %xs, 32; sub.s32 %dot, %dot, %xs; mul.lo.s32 %dot, %dot, %s4;
    ld.global.b16 %dxh, [%xh_base + 108]; cvt.f32.f16 %dx, %dxh; cvt.rn.f32.s32 %fdot, %dot;
    fma.rn.f32 %blk_sum, %fdot, %dx, %blk_sum;

    add.u32 %half, %half, 1;
    bra L_q6kd_half;

L_q6kd_accum:
    fma.rn.f32 %acc, %d, %blk_sum, %acc;
    add.u32 %blk, %blk, 4;
    bra L_q6kd_blk;

L_q6kd_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// Single-token RoPE reading `pos` dynamically from GPU device scalar `d_pos` (CUDA-Graph safe!).
.visible .entry cipanion_rope_f32_dpos(
    .param .u64 param_x,
    .param .u32 param_n_heads,
    .param .u32 param_head_dim,
    .param .u32 param_half_rope,
    .param .u64 param_d_pos,
    .param .f32 param_inv_freq_scale,
    .param .f32 param_inv_dim_log2_base,
    .param .u32 param_is_neox
)
{
    .reg .pred %p_oob, %p_neox;
    .reg .u32 %blk, %i, %n_heads, %hd, %half_rope, %pos, %is_neox, %idx0, %idx1;
    .reg .u64 %x_base, %d_pos_ptr, %h_off, %tmp64, %ptr0, %ptr1;
    .reg .f32 %inv_scale, %inv_dim_l2b, %pos_f, %i_f, %exp_v, %freq, %angle, %c, %s, %x0, %x1, %y0, %y1;

    ld.param.u64 %x_base, [param_x];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %half_rope, [param_half_rope];
    ld.param.u64 %d_pos_ptr, [param_d_pos];
    ld.param.f32 %inv_scale, [param_inv_freq_scale];
    ld.param.f32 %inv_dim_l2b, [param_inv_dim_log2_base];
    ld.param.u32 %is_neox, [param_is_neox];

    mov.u32 %blk, %ctaid.x;
    mov.u32 %i, %tid.x;
    setp.ge.u32 %p_oob, %i, %half_rope;
    @%p_oob ret;
    setp.ge.u32 %p_oob, %blk, %n_heads;
    @%p_oob ret;

    ld.global.u32 %pos, [%d_pos_ptr];

    cvt.u64.u32 %h_off, %blk;
    cvt.u64.u32 %tmp64, %hd;
    mul.lo.u64 %h_off, %h_off, %tmp64;
    shl.b64 %h_off, %h_off, 2;
    add.u64 %x_base, %x_base, %h_off;

    cvt.rn.f32.u32 %pos_f, %pos;
    mul.f32 %pos_f, %pos_f, %inv_scale;
    cvt.rn.f32.u32 %i_f, %i;
    mul.f32 %exp_v, %i_f, %inv_dim_l2b;
    ex2.approx.f32 %freq, %exp_v;
    mul.f32 %angle, %pos_f, %freq;
    cos.approx.f32 %c, %angle;
    sin.approx.f32 %s, %angle;

    setp.ne.u32 %p_neox, %is_neox, 0;
    @%p_neox bra L_roped_neox;
    shl.b32 %idx0, %i, 1;
    add.u32 %idx1, %idx0, 1;
    bra L_roped_apply;
L_roped_neox:
    mov.u32 %idx0, %i;
    add.u32 %idx1, %i, %half_rope;
L_roped_apply:
    cvt.u64.u32 %tmp64, %idx0; shl.b64 %tmp64, %tmp64, 2; add.u64 %ptr0, %x_base, %tmp64;
    cvt.u64.u32 %tmp64, %idx1; shl.b64 %tmp64, %tmp64, 2; add.u64 %ptr1, %x_base, %tmp64;
    ld.global.f32 %x0, [%ptr0];
    ld.global.f32 %x1, [%ptr1];
    mul.f32 %y0, %x0, %c;
    mul.f32 %y1, %x1, %s;
    sub.f32 %y0, %y0, %y1;
    mul.f32 %y1, %x0, %s;
    fma.rn.f32 %y1, %x1, %c, %y1;
    st.global.f32 [%ptr0], %y0;
    st.global.f32 [%ptr1], %y1;
    ret;
}

// Single-token FP16 KV-append reading `pos` dynamically from `d_pos` (CUDA-Graph safe!).
.visible .entry cipanion_kv_append_f16_dpos(
    .param .u64 param_k_cache,
    .param .u64 param_v_cache,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u32 param_kv_dim,
    .param .u64 param_d_pos
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %d, %kv_dim, %dst_pos;
    .reg .b16 %kh, %vh;
    .reg .u64 %kc, %vc, %ki, %vi, %d_pos_ptr, %in_off, %dst_off, %ptr;
    .reg .f32 %kf, %vf;

    ld.param.u64 %kc, [param_k_cache];
    ld.param.u64 %vc, [param_v_cache];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %d, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %d, %kv_dim;
    @%p_oob ret;

    ld.global.u32 %dst_pos, [%d_pos_ptr];

    cvt.u64.u32 %in_off, %d;
    shl.b64 %in_off, %in_off, 2;
    add.u64 %ptr, %ki, %in_off; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %in_off; ld.global.f32 %vf, [%ptr];
    cvt.rn.f16.f32 %kh, %kf;
    cvt.rn.f16.f32 %vh, %vf;

    cvt.u64.u32 %dst_off, %dst_pos;
    cvt.u64.u32 %in_off, %kv_dim;
    mul.lo.u64 %dst_off, %dst_off, %in_off;
    cvt.u64.u32 %in_off, %d;
    add.u64 %dst_off, %dst_off, %in_off;
    shl.b64 %dst_off, %dst_off, 1;
    add.u64 %ptr, %kc, %dst_off; st.global.b16 [%ptr], %kh;
    add.u64 %ptr, %vc, %dst_off; st.global.b16 [%ptr], %vh;
    ret;
}

// Single-token Q8_0 KV-append reading `pos` dynamically from `d_pos` (CUDA-Graph safe!).
.visible .entry cipanion_kv_append_q8_dpos(
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u32 param_kv_dim,
    .param .u64 param_d_pos
)
{
    .reg .pred %p_oob, %p_nz, %p_l0;
    .reg .u32 %blk_idx, %lane, %kv_dim, %n_blks_pos, %dst_pos, %in_elem, %dst_blk, %dst_elem;
    .reg .s32 %qki, %qvi;
    .reg .b16 %sh;
    .reg .b32 %ab_b, %shfl_b;
    .reg .u64 %kq, %ks, %vq, %vs, %ki, %vi, %d_pos_ptr, %off64, %ptr;
    .reg .f32 %kf, %vf, %ak, %av, %shfl_v, %sk, %sv, %inv_sk, %inv_sv, %qf;

    ld.param.u64 %kq, [param_k_q];
    ld.param.u64 %ks, [param_k_s];
    ld.param.u64 %vq, [param_v_q];
    ld.param.u64 %vs, [param_v_s];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];

    shr.u32 %n_blks_pos, %kv_dim, 5;
    mov.u32 %blk_idx, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %blk_idx, %n_blks_pos;
    @%p_oob ret;

    ld.global.u32 %dst_pos, [%d_pos_ptr];

    shl.b32 %in_elem, %blk_idx, 5;
    add.u32 %in_elem, %in_elem, %lane;
    cvt.u64.u32 %off64, %in_elem;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ki, %off64; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %off64; ld.global.f32 %vf, [%ptr];

    abs.f32 %ak, %kf;
    abs.f32 %av, %vf;

    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;
    mov.b32 %ab_b, %ak; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %ak, %ak, %shfl_v;

    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;
    mov.b32 %ab_b, %av; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; max.f32 %av, %av, %shfl_v;

    div.approx.f32 %sk, %ak, 0f42fe0000;
    setp.gt.f32 %p_nz, %ak, 0f00000000;
    mov.f32 %inv_sk, 0f00000000;
    @%p_nz div.approx.f32 %inv_sk, 0f42fe0000, %ak;

    div.approx.f32 %sv, %av, 0f42fe0000;
    setp.gt.f32 %p_nz, %av, 0f00000000;
    mov.f32 %inv_sv, 0f00000000;
    @%p_nz div.approx.f32 %inv_sv, 0f42fe0000, %av;

    mul.f32 %qf, %kf, %inv_sk; cvt.rni.s32.f32 %qki, %qf; min.s32 %qki, %qki, 127; max.s32 %qki, %qki, -127;
    mul.f32 %qf, %vf, %inv_sv; cvt.rni.s32.f32 %qvi, %qf; min.s32 %qvi, %qvi, 127; max.s32 %qvi, %qvi, -127;

    mad.lo.u32 %dst_blk, %dst_pos, %n_blks_pos, %blk_idx;
    shl.b32 %dst_elem, %dst_blk, 5;
    add.u32 %dst_elem, %dst_elem, %lane;
    cvt.u64.u32 %off64, %dst_elem;
    add.u64 %ptr, %kq, %off64; st.global.s8 [%ptr], %qki;
    add.u64 %ptr, %vq, %off64; st.global.s8 [%ptr], %qvi;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.u64.u32 %off64, %dst_blk;
    shl.b64 %off64, %off64, 1;
    cvt.rn.f16.f32 %sh, %sk; add.u64 %ptr, %ks, %off64; st.global.b16 [%ptr], %sh;
    cvt.rn.f16.f32 %sh, %sv; add.u64 %ptr, %vs, %off64; st.global.b16 [%ptr], %sh;
    ret;
}

// 4-wide vectorized 4-warp Split-T Q8_0 FlashAttention Decode (head_dim <= 128, head_dim % 32 == 0),
// reading `pos` dynamically from `d_pos` (CUDA-Graph safe & 4x fewer KV loads than scalar decode!).
.visible .entry cipanion_flash_attn_q8_decode_dpos(
    .param .u64 param_q,
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u64 param_d_pos,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_m[4];
    .shared .align 4 .f32 smem_l[4];
    .shared .align 16 .f32 smem_o[512];

    .reg .pred %p_oob, %p_c, %p_t, %p_l0, %p_w0, %p_wloop, %p_wpos, %p_lpos;
    .reg .u32 %h, %r_tid, %warp, %lane, %c4, %n_heads, %n_kv_heads, %hd, %pos, %attend_len;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %t, %kv_off, %blk_off, %q4, %w, %t_u32;
    .reg .s32 %qi0, %qi1, %qi2, %qi3;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %out_base, %d_pos_ptr;
    .reg .u64 %sm_m, %sm_l, %sm_o, %tmp64, %ptr;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3;
    .reg .f32 %m_i, %l_i, %m_new, %alpha, %p_val, %p_sc, %diff, %dot, %sc, %shfl_v, %score;
    .reg .f32 %m_max, %l_tot, %mw, %lw, %sw, %inv_l, %ot0, %ot1, %ot2, %ot3;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %kq_base, [param_k_q];
    ld.param.u64 %ks_base, [param_k_s];
    ld.param.u64 %vq_base, [param_v_q];
    ld.param.u64 %vs_base, [param_v_s];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    ld.global.u32 %pos, [%d_pos_ptr];
    add.u32 %attend_len, %pos, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_m, smem_m;
    mov.u64 %sm_l, smem_l;
    mov.u64 %sm_o, smem_o;

    mul.lo.u32 %t_u32, %h, %hd;
    cvt.u64.u32 %tmp64, %t_u32;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %q_base, %q_base, %tmp64;
    add.u64 %out_base, %out_base, %tmp64;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p_c cvt.u64.u32 %tmp64, %c4;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %q_base, %tmp64;
    @%p_c ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%ptr];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_faq8d_t:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_faq8d_merge;

    mov.f32 %dot, 0f00000000;
    @%p_c mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    @%p_c add.u32 %kv_off, %kv_off, %c4;
    @%p_c cvt.u64.u32 %tmp64, %kv_off;
    @%p_c add.u64 %ptr, %kq_base, %tmp64;
    @%p_c ld.global.u32 %q4, [%ptr];
    @%p_c shr.u32 %blk_off, %kv_off, 5;
    @%p_c cvt.u64.u32 %tmp64, %blk_off;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %ks_base, %tmp64;
    @%p_c ld.global.b16 %sh, [%ptr];
    @%p_c cvt.f32.f16 %sc, %sh;
    @%p_c bfe.s32 %qi0, %q4, 0, 8;  @%p_c cvt.rn.f32.s32 %k0, %qi0; @%p_c fma.rn.f32 %dot, %q0, %k0, %dot;
    @%p_c bfe.s32 %qi1, %q4, 8, 8;  @%p_c cvt.rn.f32.s32 %k1, %qi1; @%p_c fma.rn.f32 %dot, %q1, %k1, %dot;
    @%p_c bfe.s32 %qi2, %q4, 16, 8; @%p_c cvt.rn.f32.s32 %k2, %qi2; @%p_c fma.rn.f32 %dot, %q2, %k2, %dot;
    @%p_c bfe.s32 %qi3, %q4, 24, 8; @%p_c cvt.rn.f32.s32 %k3, %qi3; @%p_c fma.rn.f32 %dot, %q3, %k3, %dot;
    @%p_c mul.f32 %dot, %dot, %sc;

    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    @%p_c cvt.u64.u32 %tmp64, %kv_off;
    @%p_c add.u64 %ptr, %vq_base, %tmp64;
    @%p_c ld.global.u32 %q4, [%ptr];
    @%p_c cvt.u64.u32 %tmp64, %blk_off;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %vs_base, %tmp64;
    @%p_c ld.global.b16 %sh, [%ptr];
    @%p_c cvt.f32.f16 %sc, %sh;
    @%p_c mul.f32 %p_sc, %p_val, %sc;
    @%p_c bfe.s32 %qi0, %q4, 0, 8;  @%p_c cvt.rn.f32.s32 %k0, %qi0; @%p_c mul.f32 %o0, %o0, %alpha; @%p_c fma.rn.f32 %o0, %p_sc, %k0, %o0;
    @%p_c bfe.s32 %qi1, %q4, 8, 8;  @%p_c cvt.rn.f32.s32 %k1, %qi1; @%p_c mul.f32 %o1, %o1, %alpha; @%p_c fma.rn.f32 %o1, %p_sc, %k1, %o1;
    @%p_c bfe.s32 %qi2, %q4, 16, 8; @%p_c cvt.rn.f32.s32 %k2, %qi2; @%p_c mul.f32 %o2, %o2, %alpha; @%p_c fma.rn.f32 %o2, %p_sc, %k2, %o2;
    @%p_c bfe.s32 %qi3, %q4, 24, 8; @%p_c cvt.rn.f32.s32 %k3, %qi3; @%p_c mul.f32 %o3, %o3, %alpha; @%p_c fma.rn.f32 %o3, %p_sc, %k3, %o3;

    add.u32 %t, %t, 4;
    bra L_faq8d_t;

L_faq8d_merge:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_m, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sm_l, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %l_i;

    @%p_c shl.b32 %t_u32, %warp, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c st.shared.v4.f32 [%ptr], {%o0, %o1, %o2, %o3};

    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    and.pred %p_w0, %p_w0, %p_c;
    @!%p_w0 ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_faq8d_mmax:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faq8d_comb;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_faq8d_mmax;

L_faq8d_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %w, 0;
L_faq8d_cloop:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faq8d_fin;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_faq8d_cnext;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %t_u32, %w, 7; add.u32 %t_u32, %t_u32, %c4;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_o, %tmp64;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%ptr];
    fma.rn.f32 %ot0, %k0, %sw, %ot0;
    fma.rn.f32 %ot1, %k1, %sw, %ot1;
    fma.rn.f32 %ot2, %k2, %sw, %ot2;
    fma.rn.f32 %ot3, %k3, %sw, %ot3;
L_faq8d_cnext:
    add.u32 %w, %w, 1;
    bra L_faq8d_cloop;

L_faq8d_fin:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %ot0, %ot0, %inv_l;
    mul.f32 %ot1, %ot1, %inv_l;
    mul.f32 %ot2, %ot2, %inv_l;
    mul.f32 %ot3, %ot3, %inv_l;
    cvt.u64.u32 %tmp64, %c4; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.v4.f32 [%ptr], {%ot0, %ot1, %ot2, %ot3};
    ret;
}

// 4-wide vectorized 4-warp Split-T FP16 FlashAttention Decode (head_dim <= 128, head_dim % 4 == 0),
// reading `pos` dynamically from `d_pos` (CUDA-Graph safe!).
.visible .entry cipanion_flash_attn_f16_decode_dpos(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u64 param_d_pos,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_m[4];
    .shared .align 4 .f32 smem_l[4];
    .shared .align 16 .f32 smem_o[512];

    .reg .pred %p_oob, %p_c, %p_t, %p_l0, %p_w0, %p_wloop, %p_wpos, %p_lpos;
    .reg .u32 %h, %r_tid, %warp, %lane, %c4, %n_heads, %n_kv_heads, %hd, %pos, %attend_len;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %t, %kv_off, %w, %t_u32;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .b32 %pk0, %pk1, %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %out_base, %d_pos_ptr;
    .reg .u64 %sm_m, %sm_l, %sm_o, %tmp64, %ptr;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3;
    .reg .f32 %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %m_max, %l_tot, %mw, %lw, %sw, %inv_l, %ot0, %ot1, %ot2, %ot3;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    ld.global.u32 %pos, [%d_pos_ptr];
    add.u32 %attend_len, %pos, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_m, smem_m;
    mov.u64 %sm_l, smem_l;
    mov.u64 %sm_o, smem_o;

    mul.lo.u32 %t_u32, %h, %hd;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %q_base, %q_base, %tmp64;
    add.u64 %out_base, %out_base, %tmp64;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p_c cvt.u64.u32 %tmp64, %c4;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %q_base, %tmp64;
    @%p_c ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%ptr];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_faf16d_t:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_faf16d_merge;

    mov.f32 %dot, 0f00000000;
    @%p_c mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    @%p_c add.u32 %kv_off, %kv_off, %c4;
    @%p_c cvt.u64.u32 %tmp64, %kv_off; shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %k_base, %tmp64;
    @%p_c ld.global.v2.b32 {%pk0, %pk1}, [%ptr];
    @%p_c mov.b32 {%h0, %h1}, %pk0;
    @%p_c mov.b32 {%h2, %h3}, %pk1;
    @%p_c cvt.f32.f16 %k0, %h0; @%p_c fma.rn.f32 %dot, %q0, %k0, %dot;
    @%p_c cvt.f32.f16 %k1, %h1; @%p_c fma.rn.f32 %dot, %q1, %k1, %dot;
    @%p_c cvt.f32.f16 %k2, %h2; @%p_c fma.rn.f32 %dot, %q2, %k2, %dot;
    @%p_c cvt.f32.f16 %k3, %h3; @%p_c fma.rn.f32 %dot, %q3, %k3, %dot;

    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    @%p_c cvt.u64.u32 %tmp64, %kv_off; shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %v_base, %tmp64;
    @%p_c ld.global.v2.b32 {%pk0, %pk1}, [%ptr];
    @%p_c mov.b32 {%h0, %h1}, %pk0;
    @%p_c mov.b32 {%h2, %h3}, %pk1;
    @%p_c cvt.f32.f16 %k0, %h0; @%p_c mul.f32 %o0, %o0, %alpha; @%p_c fma.rn.f32 %o0, %p_val, %k0, %o0;
    @%p_c cvt.f32.f16 %k1, %h1; @%p_c mul.f32 %o1, %o1, %alpha; @%p_c fma.rn.f32 %o1, %p_val, %k1, %o1;
    @%p_c cvt.f32.f16 %k2, %h2; @%p_c mul.f32 %o2, %o2, %alpha; @%p_c fma.rn.f32 %o2, %p_val, %k2, %o2;
    @%p_c cvt.f32.f16 %k3, %h3; @%p_c mul.f32 %o3, %o3, %alpha; @%p_c fma.rn.f32 %o3, %p_val, %k3, %o3;

    add.u32 %t, %t, 4;
    bra L_faf16d_t;

L_faf16d_merge:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_m, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sm_l, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %l_i;

    @%p_c shl.b32 %t_u32, %warp, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c st.shared.v4.f32 [%ptr], {%o0, %o1, %o2, %o3};

    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    and.pred %p_w0, %p_w0, %p_c;
    @!%p_w0 ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_faf16d_mmax:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faf16d_comb;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_faf16d_mmax;

L_faf16d_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %w, 0;
L_faf16d_cloop:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faf16d_fin;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_faf16d_cnext;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %t_u32, %w, 7; add.u32 %t_u32, %t_u32, %c4;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_o, %tmp64;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%ptr];
    fma.rn.f32 %ot0, %k0, %sw, %ot0;
    fma.rn.f32 %ot1, %k1, %sw, %ot1;
    fma.rn.f32 %ot2, %k2, %sw, %ot2;
    fma.rn.f32 %ot3, %k3, %sw, %ot3;
L_faf16d_cnext:
    add.u32 %w, %w, 1;
    bra L_faf16d_cloop;

L_faf16d_fin:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %ot0, %ot0, %inv_l;
    mul.f32 %ot1, %ot1, %inv_l;
    mul.f32 %ot2, %ot2, %inv_l;
    mul.f32 %ot3, %ot3, %inv_l;
    cvt.u64.u32 %tmp64, %c4; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.v4.f32 [%ptr], {%ot0, %ot1, %ot2, %ot3};
    ret;
}

// FlashDecoding Split-4 Q8_0 Decode Attention Stage 1: grid=(n_heads, 4, 1), block=128 (16 warps/head, 64+ CTAs).
// Writes unnormalized partial O[h*4+s, 128], m[h*4+s], l[h*4+s] into compact L2-resident scratch `param_part`.
.visible .entry cipanion_flash_attn_q8_decode_split_dpos(
    .param .u64 param_q,
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_part,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u64 param_d_pos,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_m[4];
    .shared .align 4 .f32 smem_l[4];
    .shared .align 16 .f32 smem_o[512];

    .reg .pred %p_oob, %p_c, %p_t, %p_l0, %p_w0, %p_w0l0, %p_wloop, %p_wpos;
    .reg .u32 %h, %split, %r_tid, %warp, %lane, %c4, %n_heads, %n_kv_heads, %hd, %pos, %attend_len;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %t, %kv_off, %blk_off, %q4, %w, %t_u32, %slot;
    .reg .s32 %qi0, %qi1, %qi2, %qi3;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %part_base, %d_pos_ptr;
    .reg .u64 %sm_m, %sm_l, %sm_o, %tmp64, %ptr, %m_off, %l_off;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3;
    .reg .f32 %m_i, %l_i, %m_new, %alpha, %p_val, %p_sc, %diff, %dot, %sc, %shfl_v, %score;
    .reg .f32 %m_max, %l_tot, %mw, %lw, %sw, %ot0, %ot1, %ot2, %ot3;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %kq_base, [param_k_q];
    ld.param.u64 %ks_base, [param_k_s];
    ld.param.u64 %vq_base, [param_v_q];
    ld.param.u64 %vs_base, [param_v_s];
    ld.param.u64 %part_base, [param_part];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %split, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    ld.global.u32 %pos, [%d_pos_ptr];
    add.u32 %attend_len, %pos, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_m, smem_m;
    mov.u64 %sm_l, smem_l;
    mov.u64 %sm_o, smem_o;

    mul.lo.u32 %t_u32, %h, %hd;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %q_base, %q_base, %tmp64;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p_c cvt.u64.u32 %tmp64, %c4;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %q_base, %tmp64;
    @%p_c ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%ptr];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    shl.b32 %t, %split, 2;
    add.u32 %t, %t, %warp;

L_faq8s_t:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_faq8s_merge;

    mov.f32 %dot, 0f00000000;
    @%p_c mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    @%p_c add.u32 %kv_off, %kv_off, %c4;
    @%p_c cvt.u64.u32 %tmp64, %kv_off;
    @%p_c add.u64 %ptr, %kq_base, %tmp64;
    @%p_c ld.global.u32 %q4, [%ptr];
    @%p_c shr.u32 %blk_off, %kv_off, 5;
    @%p_c cvt.u64.u32 %tmp64, %blk_off;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %ks_base, %tmp64;
    @%p_c ld.global.b16 %sh, [%ptr];
    @%p_c cvt.f32.f16 %sc, %sh;
    @%p_c bfe.s32 %qi0, %q4, 0, 8;  @%p_c cvt.rn.f32.s32 %k0, %qi0; @%p_c fma.rn.f32 %dot, %q0, %k0, %dot;
    @%p_c bfe.s32 %qi1, %q4, 8, 8;  @%p_c cvt.rn.f32.s32 %k1, %qi1; @%p_c fma.rn.f32 %dot, %q1, %k1, %dot;
    @%p_c bfe.s32 %qi2, %q4, 16, 8; @%p_c cvt.rn.f32.s32 %k2, %qi2; @%p_c fma.rn.f32 %dot, %q2, %k2, %dot;
    @%p_c bfe.s32 %qi3, %q4, 24, 8; @%p_c cvt.rn.f32.s32 %k3, %qi3; @%p_c fma.rn.f32 %dot, %q3, %k3, %dot;
    @%p_c mul.f32 %dot, %dot, %sc;

    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    @%p_c cvt.u64.u32 %tmp64, %kv_off;
    @%p_c add.u64 %ptr, %vq_base, %tmp64;
    @%p_c ld.global.u32 %q4, [%ptr];
    @%p_c cvt.u64.u32 %tmp64, %blk_off;
    @%p_c shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %vs_base, %tmp64;
    @%p_c ld.global.b16 %sh, [%ptr];
    @%p_c cvt.f32.f16 %sc, %sh;
    @%p_c mul.f32 %p_sc, %p_val, %sc;
    @%p_c bfe.s32 %qi0, %q4, 0, 8;  @%p_c cvt.rn.f32.s32 %k0, %qi0; @%p_c mul.f32 %o0, %o0, %alpha; @%p_c fma.rn.f32 %o0, %p_sc, %k0, %o0;
    @%p_c bfe.s32 %qi1, %q4, 8, 8;  @%p_c cvt.rn.f32.s32 %k1, %qi1; @%p_c mul.f32 %o1, %o1, %alpha; @%p_c fma.rn.f32 %o1, %p_sc, %k1, %o1;
    @%p_c bfe.s32 %qi2, %q4, 16, 8; @%p_c cvt.rn.f32.s32 %k2, %qi2; @%p_c mul.f32 %o2, %o2, %alpha; @%p_c fma.rn.f32 %o2, %p_sc, %k2, %o2;
    @%p_c bfe.s32 %qi3, %q4, 24, 8; @%p_c cvt.rn.f32.s32 %k3, %qi3; @%p_c mul.f32 %o3, %o3, %alpha; @%p_c fma.rn.f32 %o3, %p_sc, %k3, %o3;

    add.u32 %t, %t, 16;
    bra L_faq8s_t;

L_faq8s_merge:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_m, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sm_l, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %l_i;

    @%p_c shl.b32 %t_u32, %warp, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c st.shared.v4.f32 [%ptr], {%o0, %o1, %o2, %o3};

    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_faq8s_mmax:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faq8s_comb;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_faq8s_mmax;

L_faq8s_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %w, 0;
L_faq8s_cloop:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faq8s_store;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_faq8s_cnext;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    @%p_c shl.b32 %t_u32, %w, 7; @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32; @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%ptr];
    @%p_c fma.rn.f32 %ot0, %k0, %sw, %ot0;
    @%p_c fma.rn.f32 %ot1, %k1, %sw, %ot1;
    @%p_c fma.rn.f32 %ot2, %k2, %sw, %ot2;
    @%p_c fma.rn.f32 %ot3, %k3, %sw, %ot3;
L_faq8s_cnext:
    add.u32 %w, %w, 1;
    bra L_faq8s_cloop;

L_faq8s_store:
    shl.b32 %slot, %h, 2;
    add.u32 %slot, %slot, %split;
    @%p_c shl.b32 %t_u32, %slot, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32; @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %part_base, %tmp64;
    @%p_c st.global.v4.f32 [%ptr], {%ot0, %ot1, %ot2, %ot3};

    setp.eq.u32 %p_w0l0, %lane, 0;
    @!%p_w0l0 ret;
    cvt.u64.u32 %m_off, %n_heads; shl.b64 %m_off, %m_off, 11;
    cvt.u64.u32 %l_off, %n_heads; shl.b64 %l_off, %l_off, 4; add.u64 %l_off, %m_off, %l_off;
    cvt.u64.u32 %tmp64, %slot; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %m_off; add.u64 %ptr, %ptr, %tmp64; st.global.f32 [%ptr], %m_max;
    add.u64 %ptr, %part_base, %l_off; add.u64 %ptr, %ptr, %tmp64; st.global.f32 [%ptr], %l_tot;
    ret;
}

// FlashDecoding Split-4 FP16 Decode Attention Stage 1: grid=(n_heads, 4, 1), block=128.
.visible .entry cipanion_flash_attn_f16_decode_split_dpos(
    .param .u64 param_q,
    .param .u64 param_k,
    .param .u64 param_v,
    .param .u64 param_part,
    .param .u32 param_n_heads,
    .param .u32 param_n_kv_heads,
    .param .u32 param_head_dim,
    .param .u64 param_d_pos,
    .param .f32 param_scale
)
{
    .shared .align 4 .f32 smem_m[4];
    .shared .align 4 .f32 smem_l[4];
    .shared .align 16 .f32 smem_o[512];

    .reg .pred %p_oob, %p_c, %p_t, %p_l0, %p_w0, %p_w0l0, %p_wloop, %p_wpos;
    .reg .u32 %h, %split, %r_tid, %warp, %lane, %c4, %n_heads, %n_kv_heads, %hd, %pos, %attend_len;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %t, %kv_off, %w, %t_u32, %slot;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .b32 %pk0, %pk1, %dot_b, %shfl_b;
    .reg .u64 %q_base, %k_base, %v_base, %part_base, %d_pos_ptr;
    .reg .u64 %sm_m, %sm_l, %sm_o, %tmp64, %ptr, %m_off, %l_off;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3;
    .reg .f32 %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score;
    .reg .f32 %m_max, %l_tot, %mw, %lw, %sw, %ot0, %ot1, %ot2, %ot3;

    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %k_base, [param_k];
    ld.param.u64 %v_base, [param_v];
    ld.param.u64 %part_base, [param_part];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %n_kv_heads, [param_n_kv_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];
    ld.param.f32 %scale, [param_scale];

    mov.u32 %h, %ctaid.x;
    mov.u32 %split, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    ld.global.u32 %pos, [%d_pos_ptr];
    add.u32 %attend_len, %pos, 1;

    div.u32 %kv_group, %n_heads, %n_kv_heads;
    div.u32 %kv_h, %h, %kv_group;
    mul.lo.u32 %pos_stride, %n_kv_heads, %hd;
    mul.lo.u32 %kv_base_h, %kv_h, %hd;

    mov.u64 %sm_m, smem_m;
    mov.u64 %sm_l, smem_l;
    mov.u64 %sm_o, smem_o;

    mul.lo.u32 %t_u32, %h, %hd;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %q_base, %q_base, %tmp64;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p_c cvt.u64.u32 %tmp64, %c4;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %q_base, %tmp64;
    @%p_c ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%ptr];

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    shl.b32 %t, %split, 2;
    add.u32 %t, %t, %warp;

L_faf16s_t:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_faf16s_merge;

    mov.f32 %dot, 0f00000000;
    @%p_c mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    @%p_c add.u32 %kv_off, %kv_off, %c4;
    @%p_c cvt.u64.u32 %tmp64, %kv_off; shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %k_base, %tmp64;
    @%p_c ld.global.v2.b32 {%pk0, %pk1}, [%ptr];
    @%p_c mov.b32 {%h0, %h1}, %pk0;
    @%p_c mov.b32 {%h2, %h3}, %pk1;
    @%p_c cvt.f32.f16 %k0, %h0; @%p_c fma.rn.f32 %dot, %q0, %k0, %dot;
    @%p_c cvt.f32.f16 %k1, %h1; @%p_c fma.rn.f32 %dot, %q1, %k1, %dot;
    @%p_c cvt.f32.f16 %k2, %h2; @%p_c fma.rn.f32 %dot, %q2, %k2, %dot;
    @%p_c cvt.f32.f16 %k3, %h3; @%p_c fma.rn.f32 %dot, %q3, %k3, %dot;

    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;
    mov.b32 %dot_b, %dot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %dot, %dot, %shfl_v;

    mul.f32 %score, %dot, %scale;
    max.f32 %m_new, %m_i, %score;
    sub.f32 %diff, %m_i, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %score, %m_new; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %p_val, %diff;
    fma.rn.f32 %l_i, %l_i, %alpha, %p_val;
    mov.f32 %m_i, %m_new;

    @%p_c cvt.u64.u32 %tmp64, %kv_off; shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %v_base, %tmp64;
    @%p_c ld.global.v2.b32 {%pk0, %pk1}, [%ptr];
    @%p_c mov.b32 {%h0, %h1}, %pk0;
    @%p_c mov.b32 {%h2, %h3}, %pk1;
    @%p_c cvt.f32.f16 %k0, %h0; @%p_c mul.f32 %o0, %o0, %alpha; @%p_c fma.rn.f32 %o0, %p_val, %k0, %o0;
    @%p_c cvt.f32.f16 %k1, %h1; @%p_c mul.f32 %o1, %o1, %alpha; @%p_c fma.rn.f32 %o1, %p_val, %k1, %o1;
    @%p_c cvt.f32.f16 %k2, %h2; @%p_c mul.f32 %o2, %o2, %alpha; @%p_c fma.rn.f32 %o2, %p_val, %k2, %o2;
    @%p_c cvt.f32.f16 %k3, %h3; @%p_c mul.f32 %o3, %o3, %alpha; @%p_c fma.rn.f32 %o3, %p_val, %k3, %o3;

    add.u32 %t, %t, 16;
    bra L_faf16s_t;

L_faf16s_merge:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_m, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sm_l, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %l_i;

    @%p_c shl.b32 %t_u32, %warp, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c st.shared.v4.f32 [%ptr], {%o0, %o1, %o2, %o3};

    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_faf16s_mmax:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faf16s_comb;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_faf16s_mmax;

L_faf16s_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %w, 0;
L_faf16s_cloop:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faf16s_store;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_faf16s_cnext;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    @%p_c shl.b32 %t_u32, %w, 7; @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32; @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%ptr];
    @%p_c fma.rn.f32 %ot0, %k0, %sw, %ot0;
    @%p_c fma.rn.f32 %ot1, %k1, %sw, %ot1;
    @%p_c fma.rn.f32 %ot2, %k2, %sw, %ot2;
    @%p_c fma.rn.f32 %ot3, %k3, %sw, %ot3;
L_faf16s_cnext:
    add.u32 %w, %w, 1;
    bra L_faf16s_cloop;

L_faf16s_store:
    shl.b32 %slot, %h, 2;
    add.u32 %slot, %slot, %split;
    @%p_c shl.b32 %t_u32, %slot, 7;
    @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32; @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %part_base, %tmp64;
    @%p_c st.global.v4.f32 [%ptr], {%ot0, %ot1, %ot2, %ot3};

    setp.eq.u32 %p_w0l0, %lane, 0;
    @!%p_w0l0 ret;
    cvt.u64.u32 %m_off, %n_heads; shl.b64 %m_off, %m_off, 11;
    cvt.u64.u32 %l_off, %n_heads; shl.b64 %l_off, %l_off, 4; add.u64 %l_off, %m_off, %l_off;
    cvt.u64.u32 %tmp64, %slot; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %m_off; add.u64 %ptr, %ptr, %tmp64; st.global.f32 [%ptr], %m_max;
    add.u64 %ptr, %part_base, %l_off; add.u64 %ptr, %ptr, %tmp64; st.global.f32 [%ptr], %l_tot;
    ret;
}

// FlashDecoding Split-4 Stage 2 Reduce: grid=(n_heads, 1, 1), block=32 (1 warp merges 4 splits from L2).
.visible .entry cipanion_flash_attn_decode_reduce(
    .param .u64 param_part,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_head_dim
)
{
    .reg .pred %p_oob, %p_c, %p_sloop, %p_spos, %p_lpos;
    .reg .u32 %h, %lane, %c4, %n_heads, %hd, %s, %slot, %t_u32;
    .reg .u64 %part_base, %out_base, %m_off, %l_off, %tmp64, %ptr;
    .reg .f32 %m_max, %l_tot, %ms, %ls, %diff, %sw, %inv_l;
    .reg .f32 %k0, %k1, %k2, %k3, %ot0, %ot1, %ot2, %ot3;

    ld.param.u64 %part_base, [param_part];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %hd, [param_head_dim];

    mov.u32 %h, %ctaid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    mov.u32 %lane, %tid.x;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;
    @!%p_c ret;

    cvt.u64.u32 %m_off, %n_heads; shl.b64 %m_off, %m_off, 11;
    cvt.u64.u32 %l_off, %n_heads; shl.b64 %l_off, %l_off, 4; add.u64 %l_off, %m_off, %l_off;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %s, 0;
L_far_mmax:
    setp.lt.u32 %p_sloop, %s, 4;
    @!%p_sloop bra L_far_comb;
    shl.b32 %slot, %h, 2; add.u32 %slot, %slot, %s;
    cvt.u64.u32 %tmp64, %slot; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %l_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ls, [%ptr];
    setp.gt.f32 %p_spos, %ls, 0f00000000;
    add.u64 %ptr, %part_base, %m_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ms, [%ptr];
    @%p_spos max.f32 %m_max, %m_max, %ms;
    add.u32 %s, %s, 1;
    bra L_far_mmax;

L_far_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %s, 0;
L_far_cloop:
    setp.lt.u32 %p_sloop, %s, 4;
    @!%p_sloop bra L_far_fin;
    shl.b32 %slot, %h, 2; add.u32 %slot, %slot, %s;
    cvt.u64.u32 %tmp64, %slot; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %l_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ls, [%ptr];
    setp.gt.f32 %p_spos, %ls, 0f00000000;
    @!%p_spos bra L_far_cnext;
    add.u64 %ptr, %part_base, %m_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ms, [%ptr];
    sub.f32 %diff, %ms, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %ls, %sw, %l_tot;
    shl.b32 %t_u32, %slot, 7; add.u32 %t_u32, %t_u32, %c4;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %tmp64;
    ld.global.v4.f32 {%k0, %k1, %k2, %k3}, [%ptr];
    fma.rn.f32 %ot0, %k0, %sw, %ot0;
    fma.rn.f32 %ot1, %k1, %sw, %ot1;
    fma.rn.f32 %ot2, %k2, %sw, %ot2;
    fma.rn.f32 %ot3, %k3, %sw, %ot3;
L_far_cnext:
    add.u32 %s, %s, 1;
    bra L_far_cloop;

L_far_fin:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %ot0, %ot0, %inv_l;
    mul.f32 %ot1, %ot1, %inv_l;
    mul.f32 %ot2, %ot2, %inv_l;
    mul.f32 %ot3, %ot3, %inv_l;
    mul.lo.u32 %t_u32, %h, %hd; add.u32 %t_u32, %t_u32, %c4;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.v4.f32 [%ptr], {%ot0, %ot1, %ot2, %ot3};
    ret;
}
"#,
    "\0"
);

struct CudaDriverFns {
    cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult>,
    cu_module_unload: Option<unsafe extern "C" fn(CUmodule) -> CUresult>,
    cu_primary_ctx_release: Option<unsafe extern "C" fn(CUdevice) -> CUresult>,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_mem_alloc_host: Option<unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult>,
    cu_mem_free_host: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    cu_event_create: Option<unsafe extern "C" fn(*mut *mut c_void, u32) -> CUresult>,
    cu_event_record: Option<unsafe extern "C" fn(*mut c_void, CUstream) -> CUresult>,
    cu_event_synchronize: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    cu_event_destroy: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    cu_memcpy_htod_async:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cu_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    cu_memcpy_dtod_async:
        Option<unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult>,
    cu_stream_wait_event: Option<unsafe extern "C" fn(CUstream, *mut c_void, u32) -> CUresult>,
    cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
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
    // Optional CUDA Graph Capture driver APIs (CUDA 10.0+ / Driver 418+)
    cu_stream_begin_capture: Option<unsafe extern "C" fn(CUstream, u32) -> CUresult>,
    cu_stream_end_capture: Option<unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult>,
    cu_graph_instantiate_with_flags:
        Option<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult>,
    cu_graph_launch: Option<unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult>,
    cu_graph_exec_destroy: Option<unsafe extern "C" fn(CUgraphExec) -> CUresult>,
    cu_graph_destroy: Option<unsafe extern "C" fn(CUgraph) -> CUresult>,
}

#[derive(Default, Clone, Copy)]
pub struct GpuProfileBreakdown {
    pub rmsnorm_us: u64,
    pub qkv_us: u64,
    pub qk_norm_rope_us: u64,
    pub kv_append_us: u64,
    pub flash_attn_us: u64,
    pub post_attn_ffn_us: u64,
    pub lm_head_us: u64,
    pub tc_cvt_x_us: u64,
    pub tc_dequant_w_us: u64,
    pub tc_gemm_us: u64,
    pub matvec_us: u64,
    pub layer_calls: u64,
}

fn gpu_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CIPANION_PROFILE_GPU")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[derive(Clone, Copy)]
struct GpuFullDecodeGraph {
    exec: CUgraphExec,
    hidden_dim: usize,
    vocab_size: usize,
    ptr_sig: u64,
}

/// Storage and quantization mode for the persistent GPU-resident KV-cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuKvMode {
    F16,
    #[default]
    Q8_0,
    Q4_0,
    TurboQuant,
}

impl GpuKvMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::TurboQuant => "turboquant",
        }
    }

    #[inline]
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F16)
    }

    #[inline]
    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4_0 | Self::TurboQuant)
    }

    #[inline]
    pub const fn apply_wht_u32(self) -> u32 {
        if matches!(self, Self::TurboQuant) { 1 } else { 0 }
    }

    #[inline]
    pub const fn data_bytes_per_pos(self, kv_dim: usize) -> usize {
        match self {
            Self::F16 => kv_dim * 2,
            Self::Q8_0 => kv_dim,
            Self::Q4_0 | Self::TurboQuant => kv_dim / 2,
        }
    }

    #[inline]
    pub const fn scale_bytes_per_pos(self, kv_dim: usize) -> usize {
        match self {
            Self::F16 => 0,
            Self::Q8_0 | Self::Q4_0 | Self::TurboQuant => (kv_dim / 32) * 2,
        }
    }
}

/// Hardware summary of one discovered NVIDIA CUDA device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub total_vram_bytes: u64,
}

/// Telemetry snapshot summarizing active GPU-resident / HPC optimizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaHpcStats {
    pub kv_mode: &'static str,
    pub graph_captures: u64,
    pub graph_launches: u64,
    pub argmax_graph_launches: u64,
    pub fused_norm_q8_active: bool,
    pub pinned_staging_active: bool,
    pub packed_moe_direct_hits: u64,
    pub packed_moe_experts: usize,
    pub packed_moe_bytes: usize,
    pub gpu_count: usize,
    pub total_cluster_vram_bytes: u64,
    pub nccl_available: bool,
    pub cublaslt_available: bool,
    pub cublaslt_gemm_launches: u64,
    pub tp_size: usize,
    pub nccl_comm_active: bool,
    pub pinned_host_bank_experts: usize,
    pub pinned_host_bank_bytes: usize,
    pub zero_copy_dma_hits: u64,
    pub zero_copy_dma_bytes: u64,
}

const CU_MEMHOSTREGISTER_PORTABLE: u32 = 0x01;

#[derive(Default)]
struct PinnedHostBankState {
    context_alive: bool,
    ranges: Vec<(usize, usize)>,
    total_bytes: usize,
}

struct PinnedHostBank {
    context: CUcontext,
    cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_mem_host_register: Option<unsafe extern "C" fn(*mut c_void, usize, u32) -> CUresult>,
    cu_mem_host_unregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    state: Mutex<PinnedHostBankState>,
    zero_copy_hits: AtomicU64,
    zero_copy_bytes: AtomicU64,
}

// SAFETY: Accesses to `context` are guarded by `state` mutex (`context_alive`) and `cu_ctx_set_current`.
unsafe impl Send for PinnedHostBank {}
unsafe impl Sync for PinnedHostBank {}

impl PinnedHostBank {
    fn new(
        context: CUcontext,
        cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
        cu_mem_host_register: Option<unsafe extern "C" fn(*mut c_void, usize, u32) -> CUresult>,
        cu_mem_host_unregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    ) -> Arc<Self> {
        Arc::new(Self {
            context,
            cu_ctx_set_current,
            cu_mem_host_register,
            cu_mem_host_unregister,
            state: Mutex::new(PinnedHostBankState {
                context_alive: true,
                ranges: Vec::new(),
                total_bytes: 0,
            }),
            zero_copy_hits: AtomicU64::new(0),
            zero_copy_bytes: AtomicU64::new(0),
        })
    }

    fn register(self: &Arc<Self>, ptr: *const u8, len: usize) -> Option<PinnedHostRamGuard> {
        if ptr.is_null() || len == 0 {
            return None;
        }
        let reg = self.cu_mem_host_register?;
        let _unreg = self.cu_mem_host_unregister?;
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !st.context_alive {
            return None;
        }
        let addr = ptr as usize;
        if st.ranges.iter().any(|&(b, c)| addr >= b && addr < b.saturating_add(c)) {
            return None;
        }
        unsafe {
            let _ = (self.cu_ctx_set_current)(self.context);
            let mut res = reg(ptr as *mut c_void, len, CU_MEMHOSTREGISTER_PORTABLE);
            if res != CUDA_SUCCESS {
                res = reg(ptr as *mut c_void, len, 0);
            }
            if res != CUDA_SUCCESS {
                return None;
            }
        }
        st.ranges.push((addr, len));
        st.total_bytes = st.total_bytes.saturating_add(len);
        Some(PinnedHostRamGuard {
            bank: Arc::clone(self),
            ptr: addr,
            len,
        })
    }

    fn unregister(&self, ptr: usize, len: usize) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(pos) = st.ranges.iter().position(|&(b, c)| b == ptr && c == len) else {
            return;
        };
        st.ranges.swap_remove(pos);
        st.total_bytes = st.total_bytes.saturating_sub(len);
        if st.context_alive
            && let Some(unreg) = self.cu_mem_host_unregister
        {
            unsafe {
                let _ = (self.cu_ctx_set_current)(self.context);
                let _ = unreg(ptr as *mut c_void);
            }
        }
    }

    fn unregister_all_on_ctx_drop(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !st.context_alive {
            return;
        }
        let drained = std::mem::take(&mut st.ranges);
        st.total_bytes = 0;
        st.context_alive = false;
        if let Some(unreg) = self.cu_mem_host_unregister {
            unsafe {
                let _ = (self.cu_ctx_set_current)(self.context);
                for (addr, _len) in drained {
                    let _ = unreg(addr as *mut c_void);
                }
            }
        }
    }

    fn contains_range(&self, ptr: usize, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let end = ptr.saturating_add(len);
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.context_alive
            && st
                .ranges
                .iter()
                .any(|&(base, cap)| ptr >= base && end <= base.saturating_add(cap))
    }

    #[inline]
    fn record_zero_copy_hit(&self, bytes: usize) {
        self.zero_copy_hits.fetch_add(1, Ordering::Relaxed);
        self.zero_copy_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    fn stats(&self) -> (usize, usize, u64, u64) {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (
            st.ranges.len(),
            st.total_bytes,
            self.zero_copy_hits.load(Ordering::Relaxed),
            self.zero_copy_bytes.load(Ordering::Relaxed),
        )
    }
}

/// RAII guard unregistering a page-locked DDR5 host RAM expert buffer before deallocation.
pub struct PinnedHostRamGuard {
    bank: Arc<PinnedHostBank>,
    ptr: usize,
    len: usize,
}

impl PinnedHostRamGuard {
    /// Base host pointer registered via `cuMemHostRegister`.
    #[inline]
    pub const fn ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    /// Page-locked byte capacity registered with CUDA.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len
    }
}

impl Drop for PinnedHostRamGuard {
    fn drop(&mut self) {
        self.bank.unregister(self.ptr, self.len);
    }
}

#[derive(Clone, Copy)]
struct CublasLtCallCtx {
    handle: *mut c_void,
    d_ws: CUdeviceptr,
    ws_bytes: usize,
}

#[derive(Clone, Copy)]
struct TcGemmCtx {
    d_tc_x_f16: CUdeviceptr,
    d_tc_w_f16: CUdeviceptr,
    tc_w_cap: usize,
    cublaslt: Option<CublasLtCallCtx>,
}

#[derive(Default)]
struct GpuResidentState {
    kv_k_layers: Vec<CUdeviceptr>,
    kv_v_layers: Vec<CUdeviceptr>,
    /// Per-block FP16 scale buffers for GPU-resident Q8_0/Q4_0/TurboQuant KV-cache (empty when FP16).
    kv_k_scales: Vec<CUdeviceptr>,
    kv_v_scales: Vec<CUdeviceptr>,
    kv_mode: GpuKvMode,
    kv_n_layers: usize,
    kv_n_kv_heads: usize,
    kv_head_dim: usize,
    kv_max_seq_len: usize,
    /// 4-byte GPU-resident sequence position scalar updated asynchronously before each decode step
    /// so a single captured full-model CUDA Graph executes every layer + LM head across all positions.
    d_pos: CUdeviceptr,
    /// Persistent host-side 4-byte staging slot for async `d_pos` uploads (fallback when unpinned).
    h_pos_staging: u32,
    /// Page-locked host staging pointers (`cuMemAllocHost`) for zero-bounce graph DMA.
    h_pinned_pos: *mut u32,
    h_pinned_argmax: *mut u32,
    h_pinned_hidden: *mut f32,
    h_pinned_hidden_cap: usize,
    /// In-graph GPU argmax scratch & winning token output (`128 * 4B` val, `128 * 4B` idx, `16B` token).
    d_argmax_part_val: CUdeviceptr,
    d_argmax_part_idx: CUdeviceptr,
    d_argmax_tok: CUdeviceptr,
    argmax_graph_launches: u64,
    d_hidden: CUdeviceptr,
    hidden_cap: usize,
    d_normed: CUdeviceptr,
    normed_cap: usize,
    d_q: CUdeviceptr,
    q_cap: usize,
    d_k: CUdeviceptr,
    k_cap: usize,
    d_v: CUdeviceptr,
    v_cap: usize,
    d_attn_out: CUdeviceptr,
    attn_out_cap: usize,
    d_proj_out: CUdeviceptr,
    proj_out_cap: usize,
    d_gate: CUdeviceptr,
    gate_cap: usize,
    d_up: CUdeviceptr,
    up_cap: usize,
    d_logits: CUdeviceptr,
    logits_cap: usize,
    /// Compact Tensor Core WMMA / `cublasLt` prefill scratch buffers (FP16 activations + tiled FP16 weight strip).
    d_tc_x_f16: CUdeviceptr,
    tc_x_f16_cap: usize,
    d_tc_w_f16: CUdeviceptr,
    tc_w_f16_cap: usize,
    /// Persistent `cublasLtHandle_t` + scratch workspace for Tensor Core batched GEMM acceleration.
    cublaslt_handle: *mut c_void,
    cublaslt_init_attempted: bool,
    d_cublaslt_ws: CUdeviceptr,
    cublaslt_ws_cap: usize,
    /// Compact Q8_1 quantized single-token activation scratch buffer for dp4a decode matvecs.
    d_x_q8_1: CUdeviceptr,
    x_q8_1_cap: usize,
    /// Compact L2-resident Split-4 FlashDecoding partial `(O, m, l)` scratch buffer.
    d_fa_partial: CUdeviceptr,
    fa_partial_cap: usize,
    /// Flat device array storing per-slot logical->physical KV block tables for PagedAttention.
    d_block_tables: CUdeviceptr,
    block_tables_cap: usize,
    /// Scratch buffers for Gated Full Attention (`AttnQ` with `2 * q_dim` rows -> split `d_q` + `d_attn_gate`).
    d_q_gate: CUdeviceptr,
    q_gate_cap: usize,
    d_attn_gate: CUdeviceptr,
    attn_gate_cap: usize,
    /// Scratch buffers for Gated DeltaNet hybrid linear attention layers.
    d_dn_qkv: CUdeviceptr,
    dn_qkv_cap: usize,
    d_dn_z: CUdeviceptr,
    dn_z_cap: usize,
    d_dn_beta: CUdeviceptr,
    dn_beta_cap: usize,
    d_dn_alpha: CUdeviceptr,
    dn_alpha_cap: usize,
    d_dn_conv_out: CUdeviceptr,
    dn_conv_out_cap: usize,
    d_dn_tmp: CUdeviceptr,
    dn_tmp_cap: usize,
    /// Per-layer GPU-resident rolling convolution history `[conv_dim * (d_conv - 1)]`.
    deltanet_conv_hist: HashMap<usize, (CUdeviceptr, usize)>,
    /// Per-layer GPU-resident Gated DeltaNet recurrent state `[n_v_heads * head_dim * head_dim]`.
    deltanet_ssm_state: HashMap<usize, (CUdeviceptr, usize)>,
    /// Scratch buffers for GPU-resident & fused CUDA MoE execution.
    d_moe_router: CUdeviceptr,
    moe_router_cap: usize,
    d_moe_accum: CUdeviceptr,
    moe_accum_cap: usize,
    d_moe_in: CUdeviceptr,
    moe_in_cap: usize,
    d_moe_tok_ids: CUdeviceptr,
    moe_tok_ids_cap: usize,
    d_moe_weights: CUdeviceptr,
    moe_weights_cap: usize,
    d_shexp_dot: CUdeviceptr,
    shexp_dot_cap: usize,
    d_moe_topk_ids: CUdeviceptr,
    moe_topk_ids_cap: usize,
    d_moe_topk_weights: CUdeviceptr,
    moe_topk_weights_cap: usize,
    d_moe_bias_tmp: CUdeviceptr,
    moe_bias_tmp_cap: usize,
    /// Captured single-token Post-Attention + FFN CUDA Graphs keyed by `(layer_idx, signature)`.
    ffn_graphs: HashMap<(usize, u64), CUgraphExec>,
    /// Captured full-model decode CUDA Graph covering all Transformer layers + final RMSNorm + LM head.
    full_decode_graph: Option<GpuFullDecodeGraph>,
    capturing_full_graph: bool,
    full_graph_capture_aborted: bool,
    full_graph_disabled: bool,
    graph_captures: u64,
    graph_launches: u64,
    profile: GpuProfileBreakdown,
}

/// Runtime-tunable CUDA kernel dispatch geometry & Tensor Core thresholds (`Default`: 4 warps/CTA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaDispatchConfig {
    /// Warps per CTA for MatVec/MatMul PTX kernels (`2`, `4`, or `8` -> `64`, `128`, or `256` threads).
    pub matvec_warps_per_cta: u32,
    /// Prefer integer `dp4a.s32` dot-product decode kernels when dimensions & weight quant align.
    pub prefer_dp4a: bool,
    /// Minimum batch size (`16` or `32`) to trigger dequant+TensorCore prefill for `Q4_K`/`Q6_K`/`Q8_0`.
    pub tc_min_batch: usize,
    /// Strip buffer size in MiB (`16`, `32`, or `64`) for Tensor Core quantized prefill dequantization.
    pub tc_strip_mib: usize,
}

impl Default for CudaDispatchConfig {
    fn default() -> Self {
        Self {
            matvec_warps_per_cta: 4,
            prefer_dp4a: true,
            tc_min_batch: 32,
            tc_strip_mib: 32,
        }
    }
}

#[derive(Clone, Copy)]
struct VramCacheEntry {
    ptr: CUdeviceptr,
    bytes: usize,
    access_count: u64,
    last_tick: u64,
    pinned: bool,
    owns_allocation: bool,
}

struct PackedMoeVramSlab {
    base_ptr: CUdeviceptr,
    total_bytes: usize,
    sub_keys: Vec<(usize, u128)>,
    gate: Option<(CUdeviceptr, GgmlType, usize)>,
    up: Option<(CUdeviceptr, GgmlType, usize)>,
    down: Option<(CUdeviceptr, GgmlType, usize)>,
}

struct DeviceWorkspace {
    stream: CUstream,
    copy_stream: CUstream,
    /// Pointer-independent content-addressed Tier-1 VRAM weight cache: `(byte_len, fingerprint_128)`.
    /// Tracks access frequency + LRU recency so hot MoE experts and resident layers stay pinned in VRAM
    /// while cold one-off weights are gracefully evicted when VRAM budget is full.
    vram_cache: HashMap<(usize, u128), VramCacheEntry>,
    vram_cache_bytes: usize,
    vram_cache_budget: usize,
    vram_cache_tick: u64,
    vram_cache_hits: u64,
    vram_cache_misses: u64,
    /// Contiguous packed persistent VRAM allocations for promoted `VramHot` MoE experts `(layer, expert)`.
    packed_moe_slabs: HashMap<(u32, u32), PackedMoeVramSlab>,
    packed_moe_bytes: usize,
    packed_moe_direct_hits: u64,
    /// Bounded miss-frequency tracker enabling frequency-gated hot-expert promotion into VRAM.
    vram_miss_heat: HashMap<(usize, u128), u32>,
    vram_hot_promotions: u64,
    /// Double-buffered scratchpad in VRAM so streaming weight uploads overlap behind prior kernels.
    d_w_scratch: [CUdeviceptr; 2],
    w_scratch_cap: [usize; 2],
    w_scratch_idx: usize,
    /// Double-buffered page-locked (pinned) host staging buffers via `cuMemAllocHost_v2` for PCIe DMA.
    h_w_pinned: [*mut u8; 2],
    h_w_pinned_cap: [usize; 2],
    w_pinned_in_flight: [bool; 2],
    w_scratch_events: [*mut c_void; 2],
    w_compute_events: [*mut c_void; 2],
    w_prev_slot: Option<usize>,
    d_x: CUdeviceptr,
    x_cap: usize,
    d_y: CUdeviceptr,
    y_cap: usize,
    d_kv_k: CUdeviceptr,
    kv_k_cap: usize,
    d_kv_v: CUdeviceptr,
    kv_v_cap: usize,
    resident: GpuResidentState,
    pinned_bank: Option<Arc<PinnedHostBank>>,
}

impl Default for DeviceWorkspace {
    fn default() -> Self {
        Self {
            stream: std::ptr::null_mut(),
            copy_stream: std::ptr::null_mut(),
            vram_cache: HashMap::new(),
            vram_cache_bytes: 0,
            vram_cache_budget: 0,
            vram_cache_tick: 0,
            vram_cache_hits: 0,
            vram_cache_misses: 0,
            packed_moe_slabs: HashMap::new(),
            packed_moe_bytes: 0,
            packed_moe_direct_hits: 0,
            vram_miss_heat: HashMap::new(),
            vram_hot_promotions: 0,
            d_w_scratch: [0; 2],
            w_scratch_cap: [0; 2],
            w_scratch_idx: 0,
            h_w_pinned: [std::ptr::null_mut(); 2],
            h_w_pinned_cap: [0; 2],
            w_pinned_in_flight: [false; 2],
            w_scratch_events: [std::ptr::null_mut(); 2],
            w_compute_events: [std::ptr::null_mut(); 2],
            w_prev_slot: None,
            d_x: 0,
            x_cap: 0,
            d_y: 0,
            y_cap: 0,
            d_kv_k: 0,
            kv_k_cap: 0,
            d_kv_v: 0,
            kv_v_cap: 0,
            resident: GpuResidentState::default(),
            pinned_bank: None,
        }
    }
}

/// Borrowed quantized 2D weight matrix descriptor for zero-sync GPU-resident layer execution.
#[derive(Clone, Copy)]
pub struct GpuMatrixRef<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub n_rows: usize,
    pub n_cols: usize,
}

/// Borrowed 1D norm/bias tensor descriptor (F32 or F16/quantized, cached on GPU as F32).
#[derive(Clone, Copy)]
pub struct GpuVectorRef<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub len: usize,
}

/// Complete dense Transformer layer descriptor for single-stream GPU-resident execution
/// (zero CPU↔GPU ping-pong and zero intermediate stream synchronizations).
pub struct GpuDenseLayerParams<'a> {
    pub layer_idx: usize,
    pub start_pos: usize,
    pub batch_size: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub is_neox: bool,
    pub eps: f32,
    pub attn_norm: GpuVectorRef<'a>,
    pub wq: GpuMatrixRef<'a>,
    pub wk: GpuMatrixRef<'a>,
    pub wv: GpuMatrixRef<'a>,
    pub has_q_gate: bool,
    pub bq: Option<GpuVectorRef<'a>>,
    pub bk: Option<GpuVectorRef<'a>>,
    pub bv: Option<GpuVectorRef<'a>>,
    pub q_norm: Option<GpuVectorRef<'a>>,
    pub k_norm: Option<GpuVectorRef<'a>>,
    pub wo: GpuMatrixRef<'a>,
    pub bo: Option<GpuVectorRef<'a>>,
    pub ffn_norm: GpuVectorRef<'a>,
    pub w_gate: GpuMatrixRef<'a>,
    pub w_up: GpuMatrixRef<'a>,
    pub w_down: GpuMatrixRef<'a>,
    pub use_geglu: bool,
    pub attn_post_norm: Option<GpuVectorRef<'a>>,
    pub ffn_post_norm: Option<GpuVectorRef<'a>>,
    pub attn_scale: Option<f32>,
    pub attn_softcap: Option<f32>,
    pub sliding_window: Option<usize>,
}

/// Complete Gated DeltaNet hybrid linear-attention + dense FFN layer descriptor for single-stream
/// GPU-resident execution (Qwen 3.5 / Qwen3-Next).
pub struct GpuDeltaNetLayerParams<'a> {
    pub layer_idx: usize,
    pub batch_size: usize,
    pub hidden_dim: usize,
    pub head_dim: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_conv: usize,
    pub eps: f32,
    pub attn_norm: GpuVectorRef<'a>,
    /// Either fused `[conv_dim + value_dim, hidden_dim]` (`wqkv_gate`) or separate `wqkv` `[conv_dim, hidden_dim]`.
    pub wqkv_or_fused: GpuMatrixRef<'a>,
    pub has_fused_qkv_gate: bool,
    pub w_gate_z: Option<GpuMatrixRef<'a>>,
    /// Either fused `[2 * n_v_heads, hidden_dim]` (`w_beta_alpha`) or separate `w_beta` `[n_v_heads, hidden_dim]`.
    pub w_beta_or_fused: GpuMatrixRef<'a>,
    pub has_fused_beta_alpha: bool,
    pub w_alpha: Option<GpuMatrixRef<'a>>,
    pub dt_bias: GpuVectorRef<'a>,
    pub ssm_a: GpuVectorRef<'a>,
    pub conv_weight: GpuVectorRef<'a>,
    pub conv_bias: Option<GpuVectorRef<'a>>,
    pub ssm_norm: Option<GpuVectorRef<'a>>,
    pub ssm_out: GpuMatrixRef<'a>,
    pub ffn_norm: GpuVectorRef<'a>,
    pub w_gate: GpuMatrixRef<'a>,
    pub w_up: GpuMatrixRef<'a>,
    pub w_down: GpuMatrixRef<'a>,
}

/// Attention + Pre-FFN RMSNorm + Router projection descriptor for zero-sync GPU-resident MoE layers.
pub struct GpuMoeAttnRouterParams<'a> {
    pub layer_idx: usize,
    pub start_pos: usize,
    pub batch_size: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub is_neox: bool,
    pub eps: f32,
    pub attn_norm: GpuVectorRef<'a>,
    pub wq: GpuMatrixRef<'a>,
    pub wk: GpuMatrixRef<'a>,
    pub wv: GpuMatrixRef<'a>,
    pub has_q_gate: bool,
    pub bq: Option<GpuVectorRef<'a>>,
    pub bk: Option<GpuVectorRef<'a>>,
    pub bv: Option<GpuVectorRef<'a>>,
    pub q_norm: Option<GpuVectorRef<'a>>,
    pub k_norm: Option<GpuVectorRef<'a>>,
    pub wo: GpuMatrixRef<'a>,
    pub bo: Option<GpuVectorRef<'a>>,
    pub ffn_norm: GpuVectorRef<'a>,
    pub w_router: GpuMatrixRef<'a>,
    pub b_router: Option<GpuVectorRef<'a>>,
    pub shexp_gate: Option<GpuVectorRef<'a>>,
}

/// Gated DeltaNet Attention + Pre-FFN RMSNorm + Router descriptor for GPU-resident hybrid MoE (`qwen35moe`).
pub struct GpuDeltaNetMoeRouterParams<'a> {
    pub layer_idx: usize,
    pub batch_size: usize,
    pub hidden_dim: usize,
    pub head_dim: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_conv: usize,
    pub eps: f32,
    pub attn_norm: GpuVectorRef<'a>,
    pub wqkv_or_fused: GpuMatrixRef<'a>,
    pub has_fused_qkv_gate: bool,
    pub w_gate_z: Option<GpuMatrixRef<'a>>,
    pub w_beta_or_fused: GpuMatrixRef<'a>,
    pub has_fused_beta_alpha: bool,
    pub w_alpha: Option<GpuMatrixRef<'a>>,
    pub dt_bias: GpuVectorRef<'a>,
    pub ssm_a: GpuVectorRef<'a>,
    pub conv_weight: GpuVectorRef<'a>,
    pub conv_bias: Option<GpuVectorRef<'a>>,
    pub ssm_norm: Option<GpuVectorRef<'a>>,
    pub ssm_out: GpuMatrixRef<'a>,
    pub ffn_norm: GpuVectorRef<'a>,
    pub w_router: GpuMatrixRef<'a>,
    pub b_router: Option<GpuVectorRef<'a>>,
    pub shexp_gate: Option<GpuVectorRef<'a>>,
}

/// Final RMSNorm + LM Head descriptor executed directly on GPU before the single per-token sync.
pub struct GpuLmHeadParams<'a> {
    pub output_norm: GpuVectorRef<'a>,
    pub lm_head: GpuMatrixRef<'a>,
    pub eps: f32,
    pub final_logit_softcap: Option<f32>,
    pub logits_out: &'a mut [f32],
}

#[inline]
fn weight_fingerprint_128(w: &[u8]) -> u128 {
    let n = w.len();
    if n < 8 {
        let mut lo = n as u64;
        for (i, &b) in w.iter().enumerate() {
            lo ^= (b as u64) << ((i & 7) * 8);
        }
        return lo as u128;
    }
    let read_u64 = |off: usize| -> u64 {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&w[off..off + 8]);
        u64::from_le_bytes(buf)
    };
    let last = n - 8;
    let mut h1 = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut h2 = (n as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0x94D0_49BB_1331_11EB;
    // Sample 16 evenly spaced 8-byte probes across the entire tensor (head, body, tail).
    for i in 0..16usize {
        let off = (last * i) / 15;
        let v = read_u64(off);
        h1 = (h1 ^ v).rotate_left(19).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h2 = (h2 ^ v.rotate_left(31))
            .rotate_right(13)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

/// A single matrix projection sharing a common input activation `x_batch` inside [`CudaAccelerator::matmul_group`].
pub struct CudaMatmulTask<'a> {
    pub weight_bytes: &'a [u8],
    pub weight_type: GgmlType,
    pub n_rows: usize,
    pub out_batch: &'a mut [f32],
}

/// Live NVIDIA CUDA Driver + PTX JIT GPU compute accelerator with Resident VRAM Weight Cache
/// and non-blocking CUDA streams.
pub struct CudaAccelerator {
    device_name: String,
    vram_total_bytes: u64,
    device: CUdevice,
    context: CUcontext,
    module: CUmodule,
    module_lowbit: CUmodule,
    module_deltanet: CUmodule,
    module_quant_fast: CUmodule,
    module_hpc: CUmodule,
    d_iq_tables: CUdeviceptr,
    fn_matvec_f32: CUfunction,
    fn_matvec_f16: CUfunction,
    fn_matvec_bf16: CUfunction,
    fn_matvec_q8_0: CUfunction,
    fn_matvec_q4_0: CUfunction,
    fn_matvec_q5_0: CUfunction,
    fn_matvec_q5_1: CUfunction,
    fn_matvec_q4_k: CUfunction,
    fn_matvec_q5_k: CUfunction,
    fn_matvec_q6_k: CUfunction,
    fn_matvec_iq4_nl: CUfunction,
    fn_matvec_iq4_xs: CUfunction,
    fn_matvec_q4_1: CUfunction,
    fn_matvec_mxfp4: CUfunction,
    fn_matvec_q2_k: CUfunction,
    fn_matvec_q3_k: CUfunction,
    fn_matvec_tq1_0: CUfunction,
    fn_matvec_tq2_0: CUfunction,
    fn_matvec_iq2_xxs: CUfunction,
    fn_matvec_iq2_xs: CUfunction,
    fn_matvec_iq2_s: CUfunction,
    fn_matvec_iq3_xxs: CUfunction,
    fn_matvec_iq3_s: CUfunction,
    fn_matvec_iq1_s: CUfunction,
    fn_matvec_iq1_m: CUfunction,
    fn_f32_to_f16: CUfunction,
    fn_quantize_f32_to_q8_1: CUfunction,
    fn_matvec_q4_k_dp4a: CUfunction,
    fn_matvec_q6_k_dp4a: CUfunction,
    fn_matvec_q8_0_dp4a: CUfunction,
    fn_matvec_q4_0_dp4a: CUfunction,
    fn_matvec_q5_0_dp4a: CUfunction,
    fn_matvec_q5_k_dp4a: CUfunction,
    fn_matvec_iq4_nl_dp4a: CUfunction,
    fn_matvec_iq4_xs_dp4a: CUfunction,
    fn_matvec_mxfp4_dp4a: CUfunction,
    fn_tc_gemm_f16: CUfunction,
    fn_tc_gemm_f16_smem: CUfunction,
    fn_tc_gemm_f16_acc_smem: CUfunction,
    use_tc_fp16_acc: bool,
    fn_dequant_q4_k_to_f16: CUfunction,
    fn_dequant_q6_k_to_f16: CUfunction,
    fn_dequant_q8_0_to_f16: CUfunction,
    fn_dequant_q4_0_to_f16: CUfunction,
    fn_dequant_q5_0_to_f16: CUfunction,
    fn_dequant_iq4_nl_to_f16: CUfunction,
    fn_dequant_q5_k_to_f16: CUfunction,
    fn_dequant_bf16_to_f16: CUfunction,
    fn_dequant_q2_k_to_f16: CUfunction,
    fn_dequant_q3_k_to_f16: CUfunction,
    fn_dequant_iq4_xs_to_f16: CUfunction,
    fn_dequant_mxfp4_to_f16: CUfunction,
    fn_dequant_iq2_xxs_to_f16: CUfunction,
    fn_dequant_iq2_xs_to_f16: CUfunction,
    fn_dequant_iq2_s_to_f16: CUfunction,
    fn_dequant_iq3_xxs_to_f16: CUfunction,
    fn_dequant_iq3_s_to_f16: CUfunction,
    fn_dequant_iq1_s_to_f16: CUfunction,
    fn_dequant_iq1_m_to_f16: CUfunction,
    fn_matmul_q4_k_b8: CUfunction,
    fn_matmul_q4_k_b16: CUfunction,
    fn_matmul_q6_k_b8: CUfunction,
    fn_matmul_q6_k_b16: CUfunction,
    fn_flash_attn_f32: CUfunction,
    fn_flash_attn_f16: CUfunction,
    fn_flash_attn_nextgen_f16: CUfunction,
    fn_rmsnorm_f32: CUfunction,
    fn_rmsnorm_heads_f32: CUfunction,
    fn_rope_f32: CUfunction,
    fn_rope_f32_dpos: CUfunction,
    fn_kv_append_f16: CUfunction,
    fn_kv_append_f16_dpos: CUfunction,
    fn_flash_attn_f16_batch: CUfunction,
    fn_flash_attn_f16_decode_dpos: CUfunction,
    fn_flash_attn_f16_decode_split_dpos: CUfunction,
    fn_flash_attn_prefill_tc_f16: CUfunction,
    fn_kv_append_q8: CUfunction,
    fn_kv_append_q8_dpos: CUfunction,
    fn_flash_attn_q8_batch: CUfunction,
    fn_flash_attn_q8_decode_dpos: CUfunction,
    fn_flash_attn_q8_decode_split_dpos: CUfunction,
    fn_flash_attn_decode_reduce: CUfunction,
    fn_flash_attn_prefill_tc_q8: CUfunction,
    fn_kv_append_f16_paged: CUfunction,
    fn_kv_append_q8_paged: CUfunction,
    fn_flash_attn_f16_paged: CUfunction,
    fn_flash_attn_q8_paged: CUfunction,
    fn_add_inplace_f32: CUfunction,
    fn_add_bias_f32: CUfunction,
    fn_swiglu_inplace_f32: CUfunction,
    fn_dn_zero_f32: CUfunction,
    fn_dn_split_q_gate_f32: CUfunction,
    fn_dn_mul_sigmoid_inplace_f32: CUfunction,
    fn_dn_split_2d_rows_f32: CUfunction,
    fn_dn_beta_decay_f32: CUfunction,
    fn_dn_conv1d_silu_f32: CUfunction,
    fn_dn_l2_norm_qk_f32: CUfunction,
    fn_dn_step_f32: CUfunction,
    fn_dn_gated_rmsnorm_silu_f32: CUfunction,
    fn_moe_axpy_inplace_f32: CUfunction,
    fn_moe_gather_rows_f32: CUfunction,
    fn_moe_scatter_axpy_rows_f32: CUfunction,
    fn_geglu_inplace_f32: CUfunction,
    fn_softcap_inplace_f32: CUfunction,
    fn_flash_attn_f16_batch_ext: CUfunction,
    fn_moe_topk_route_f32: CUfunction,
    fn_rmsnorm_q8_1_f32: CUfunction,
    fn_add_rmsnorm_q8_1_f32: CUfunction,
    fn_swiglu_q8_1_f32: CUfunction,
    fn_argmax_f32_stage1: CUfunction,
    fn_argmax_f32_stage2: CUfunction,
    fn_kv_append_q4_dpos: CUfunction,
    fn_kv_append_q4_batch: CUfunction,
    fn_kv_append_q4_paged: CUfunction,
    fn_flash_attn_q4_decode_split_dpos: CUfunction,
    fn_flash_attn_decode_reduce_wht: CUfunction,
    fn_flash_attn_q4_batch: CUfunction,
    fn_flash_attn_q4_paged: CUfunction,
    fns: CudaDriverFns,
    dispatch_warps_per_cta: AtomicU32,
    dispatch_prefer_dp4a: AtomicBool,
    dispatch_tc_min_batch: AtomicUsize,
    dispatch_tc_strip_mib: AtomicUsize,
    cublaslt_gemm_launches: AtomicU64,
    pinned_bank: Arc<PinnedHostBank>,
    workspace: Mutex<DeviceWorkspace>,
}

// SAFETY: `CUcontext` is bound per-thread via `cuCtxSetCurrent` while holding `workspace` lock.
unsafe impl Send for CudaAccelerator {}
unsafe impl Sync for CudaAccelerator {}

impl CudaAccelerator {
    /// Attempts to dynamically load `nvcuda.dll` / `libcuda.so.1`, initialize the configured CUDA
    /// device (`CIPANION_CUDA_DEVICE`, defaulting to 0), and JIT-compile [`CIPANION_CUDA_PTX`].
    /// Returns `None` on systems without an NVIDIA GPU.
    pub fn try_init() -> Option<Self> {
        Self::try_init_diagnostic().ok()
    }

    /// Detailed diagnostic variant of [`Self::try_init`] returning the exact stage and `CUresult` on failure.
    pub fn try_init_diagnostic() -> std::result::Result<Self, String> {
        let ordinal = std::env::var("CIPANION_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&d| d >= 0)
            .unwrap_or(0);
        Self::try_init_device_diagnostic(ordinal)
    }

    /// Enumerates all discovered CUDA GPUs (`ordinal`, `name`, `total_vram_bytes`).
    pub fn enumerate_devices() -> Vec<CudaDeviceInfo> {
        static CACHE: std::sync::OnceLock<Vec<CudaDeviceInfo>> = std::sync::OnceLock::new();
        CACHE
            .get_or_init(|| unsafe {
                let Some(lib) = load_cuda_library() else {
                    return Vec::new();
                };
                let (Some(cu_init_p), Some(cnt_p), Some(get_p), Some(name_p), Some(mem_p)) = (
                    get_symbol(lib, b"cuInit\0"),
                    get_symbol(lib, b"cuDeviceGetCount\0"),
                    get_symbol(lib, b"cuDeviceGet\0"),
                    get_symbol(lib, b"cuDeviceGetName\0"),
                    get_symbol(lib, b"cuDeviceTotalMem_v2\0")
                        .or_else(|| get_symbol(lib, b"cuDeviceTotalMem\0")),
                ) else {
                    return Vec::new();
                };
                let cu_init: unsafe extern "C" fn(u32) -> CUresult = std::mem::transmute(cu_init_p);
                let cu_device_get_count: unsafe extern "C" fn(*mut i32) -> CUresult =
                    std::mem::transmute(cnt_p);
                let cu_device_get: unsafe extern "C" fn(*mut CUdevice, i32) -> CUresult =
                    std::mem::transmute(get_p);
                let cu_device_get_name: unsafe extern "C" fn(*mut u8, i32, CUdevice) -> CUresult =
                    std::mem::transmute(name_p);
                let cu_device_total_mem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult =
                    std::mem::transmute(mem_p);
                if cu_init(0) != CUDA_SUCCESS {
                    return Vec::new();
                }
                let mut count = 0i32;
                if cu_device_get_count(&mut count) != CUDA_SUCCESS || count <= 0 {
                    return Vec::new();
                }
                let mut out = Vec::with_capacity(count as usize);
                for ordinal in 0..count {
                    let mut dev: CUdevice = 0;
                    if cu_device_get(&mut dev, ordinal) != CUDA_SUCCESS {
                        continue;
                    }
                    let mut name_buf = [0u8; 128];
                    let _ = cu_device_get_name(name_buf.as_mut_ptr(), 128, dev);
                    let name_len = name_buf
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(name_buf.len());
                    let name = String::from_utf8_lossy(&name_buf[..name_len])
                        .trim()
                        .to_owned();
                    let mut total_mem = 0usize;
                    let _ = cu_device_total_mem(&mut total_mem, dev);
                    out.push(CudaDeviceInfo {
                        ordinal,
                        name,
                        total_vram_bytes: total_mem as u64,
                    });
                }
                out
            })
            .clone()
    }

    /// Initializes a specific CUDA device ordinal (`0..cuDeviceGetCount`) for multi-GPU pipelines.
    pub fn try_init_device_diagnostic(device_ordinal: i32) -> std::result::Result<Self, String> {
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
            let cu_primary_ctx_release: Option<unsafe extern "C" fn(CUdevice) -> CUresult> =
                get_symbol(lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|| get_symbol(lib, b"cuDevicePrimaryCtxRelease\0"))
                    .map(|p| std::mem::transmute(p));
            let cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuCtxSetCurrent\0").ok_or("missing cuCtxSetCurrent")?,
                );
            let cu_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult> =
                get_symbol(lib, b"cuMemGetInfo_v2\0")
                    .or_else(|| get_symbol(lib, b"cuMemGetInfo\0"))
                    .map(|p| std::mem::transmute(p));
            let cu_module_unload: Option<unsafe extern "C" fn(CUmodule) -> CUresult> =
                get_symbol(lib, b"cuModuleUnload\0").map(|p| std::mem::transmute(p));
            let cu_stream_create: unsafe extern "C" fn(*mut CUstream, u32) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuStreamCreate\0").ok_or("missing cuStreamCreate")?,
                );
            let cu_stream_wait_event: Option<
                unsafe extern "C" fn(CUstream, *mut c_void, u32) -> CUresult,
            > = get_symbol(lib, b"cuStreamWaitEvent\0").map(|p| std::mem::transmute(p));
            let cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuStreamSynchronize\0")
                        .ok_or("missing cuStreamSynchronize")?,
                );
            let cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuStreamDestroy_v2\0")
                        .or_else(|| get_symbol(lib, b"cuStreamDestroy\0"))
                        .ok_or("missing cuStreamDestroy")?,
                );
            let cu_stream_begin_capture: Option<
                unsafe extern "C" fn(CUstream, u32) -> CUresult,
            > = get_symbol(lib, b"cuStreamBeginCapture_v2\0")
                .or_else(|| get_symbol(lib, b"cuStreamBeginCapture\0"))
                .map(|p| std::mem::transmute(p));
            let cu_stream_end_capture: Option<
                unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
            > = get_symbol(lib, b"cuStreamEndCapture\0").map(|p| std::mem::transmute(p));
            let cu_graph_instantiate_with_flags: Option<
                unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
            > = get_symbol(lib, b"cuGraphInstantiateWithFlags\0").map(|p| std::mem::transmute(p));
            let cu_graph_launch: Option<unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult> =
                get_symbol(lib, b"cuGraphLaunch\0").map(|p| std::mem::transmute(p));
            let cu_graph_exec_destroy: Option<unsafe extern "C" fn(CUgraphExec) -> CUresult> =
                get_symbol(lib, b"cuGraphExecDestroy\0").map(|p| std::mem::transmute(p));
            let cu_graph_destroy: Option<unsafe extern "C" fn(CUgraph) -> CUresult> =
                get_symbol(lib, b"cuGraphDestroy\0").map(|p| std::mem::transmute(p));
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
            let cu_mem_alloc_host: Option<
                unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult,
            > = get_symbol(lib, b"cuMemAllocHost_v2\0")
                .or_else(|| get_symbol(lib, b"cuMemAllocHost\0"))
                .map(|p| std::mem::transmute(p));
            let cu_mem_free_host: Option<unsafe extern "C" fn(*mut c_void) -> CUresult> =
                get_symbol(lib, b"cuMemFreeHost\0").map(|p| std::mem::transmute(p));
            let cu_mem_host_register: Option<
                unsafe extern "C" fn(*mut c_void, usize, u32) -> CUresult,
            > = get_symbol(lib, b"cuMemHostRegister_v2\0")
                .or_else(|| get_symbol(lib, b"cuMemHostRegister\0"))
                .map(|p| std::mem::transmute(p));
            let cu_mem_host_unregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult> =
                get_symbol(lib, b"cuMemHostUnregister\0").map(|p| std::mem::transmute(p));
            let cu_event_create: Option<unsafe extern "C" fn(*mut *mut c_void, u32) -> CUresult> =
                get_symbol(lib, b"cuEventCreate\0").map(|p| std::mem::transmute(p));
            let cu_event_record: Option<unsafe extern "C" fn(*mut c_void, CUstream) -> CUresult> =
                get_symbol(lib, b"cuEventRecord\0").map(|p| std::mem::transmute(p));
            let cu_event_synchronize: Option<unsafe extern "C" fn(*mut c_void) -> CUresult> =
                get_symbol(lib, b"cuEventSynchronize\0").map(|p| std::mem::transmute(p));
            let cu_event_destroy: Option<unsafe extern "C" fn(*mut c_void) -> CUresult> =
                get_symbol(lib, b"cuEventDestroy_v2\0")
                    .or_else(|| get_symbol(lib, b"cuEventDestroy\0"))
                    .map(|p| std::mem::transmute(p));
            let cu_memcpy_htod_async: unsafe extern "C" fn(
                CUdeviceptr,
                *const c_void,
                usize,
                CUstream,
            ) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuMemcpyHtoDAsync_v2\0")
                    .or_else(|| get_symbol(lib, b"cuMemcpyHtoDAsync\0"))
                    .ok_or("missing cuMemcpyHtoDAsync")?,
            );
            let cu_memcpy_dtoh_async: unsafe extern "C" fn(
                *mut c_void,
                CUdeviceptr,
                usize,
                CUstream,
            ) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuMemcpyDtoHAsync_v2\0")
                    .or_else(|| get_symbol(lib, b"cuMemcpyDtoHAsync\0"))
                    .ok_or("missing cuMemcpyDtoHAsync")?,
            );
            let cu_memcpy_dtod_async: Option<
                unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
            > = get_symbol(lib, b"cuMemcpyDtoDAsync_v2\0")
                .or_else(|| get_symbol(lib, b"cuMemcpyDtoDAsync\0"))
                .map(|p| std::mem::transmute(p));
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
            if rc != CUDA_SUCCESS || count <= 0 || device_ordinal < 0 || device_ordinal >= count {
                return Err(format!(
                    "cuDeviceGetCount failed: rc={rc}, count={count}, ordinal={device_ordinal}"
                ));
            }
            let mut dev: CUdevice = 0;
            let rc = cu_device_get(&mut dev, device_ordinal);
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

            let mut module_lowbit: CUmodule = std::ptr::null_mut();
            let mut lb_err_log = [0u8; 2048];
            let mut lb_opts: [u32; 2] = [5, 6];
            let mut lb_opt_vals: [*mut c_void; 2] = [
                lb_err_log.as_mut_ptr() as *mut c_void,
                2048usize as *mut c_void,
            ];
            let rc_lb = cu_module_load_data_ex(
                &mut module_lowbit,
                crate::cuda_lowbit_ptx::CIPANION_LOWBIT_CUDA_PTX.as_ptr(),
                2,
                lb_opts.as_mut_ptr(),
                lb_opt_vals.as_mut_ptr(),
            );
            if rc_lb != CUDA_SUCCESS || module_lowbit.is_null() {
                let log_end = lb_err_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(lb_err_log.len());
                let log_str = String::from_utf8_lossy(&lb_err_log[..log_end]);
                return Err(format!(
                    "cuModuleLoadDataEx (lowbit) failed: rc={rc_lb}, log={log_str}"
                ));
            }

            let mut module_deltanet: CUmodule = std::ptr::null_mut();
            let mut dn_err_log = [0u8; 2048];
            let mut dn_opts: [u32; 2] = [5, 6];
            let mut dn_opt_vals: [*mut c_void; 2] = [
                dn_err_log.as_mut_ptr() as *mut c_void,
                2048usize as *mut c_void,
            ];
            let rc_dn = cu_module_load_data_ex(
                &mut module_deltanet,
                crate::cuda_deltanet_ptx::CIPANION_DELTANET_CUDA_PTX.as_ptr(),
                2,
                dn_opts.as_mut_ptr(),
                dn_opt_vals.as_mut_ptr(),
            );
            if rc_dn != CUDA_SUCCESS || module_deltanet.is_null() {
                let log_end = dn_err_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(dn_err_log.len());
                let log_str = String::from_utf8_lossy(&dn_err_log[..log_end]);
                return Err(format!(
                    "cuModuleLoadDataEx (deltanet) failed: rc={rc_dn}, log={log_str}"
                ));
            }

            let mut module_quant_fast: CUmodule = std::ptr::null_mut();
            let mut qf_err_log = [0u8; 2048];
            let mut qf_opts: [u32; 2] = [5, 6];
            let mut qf_opt_vals: [*mut c_void; 2] = [
                qf_err_log.as_mut_ptr() as *mut c_void,
                2048usize as *mut c_void,
            ];
            let rc_qf = cu_module_load_data_ex(
                &mut module_quant_fast,
                crate::cuda_quant_fast_ptx::CIPANION_QUANT_FAST_CUDA_PTX.as_ptr(),
                2,
                qf_opts.as_mut_ptr(),
                qf_opt_vals.as_mut_ptr(),
            );
            if rc_qf != CUDA_SUCCESS || module_quant_fast.is_null() {
                let log_end = qf_err_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(qf_err_log.len());
                let log_str = String::from_utf8_lossy(&qf_err_log[..log_end]);
                return Err(format!(
                    "cuModuleLoadDataEx (quant_fast) failed: rc={rc_qf}, log={log_str}"
                ));
            }

            let mut fn_matvec_f32: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_f16: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_bf16: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q8_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_1: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q6_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq4_nl: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq4_xs: CUfunction = std::ptr::null_mut();
            let mut fn_f32_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_quantize_f32_to_q8_1: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_k_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q6_k_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_tc_gemm_f16: CUfunction = std::ptr::null_mut();
            let mut fn_tc_gemm_f16_smem: CUfunction = std::ptr::null_mut();
            let mut fn_tc_gemm_f16_acc_smem: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q4_k_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q6_k_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q8_0_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_matmul_q4_k_b8: CUfunction = std::ptr::null_mut();
            let mut fn_matmul_q4_k_b16: CUfunction = std::ptr::null_mut();
            let mut fn_matmul_q6_k_b8: CUfunction = std::ptr::null_mut();
            let mut fn_matmul_q6_k_b16: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f32: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_nextgen_f16: CUfunction = std::ptr::null_mut();
            let mut fn_rmsnorm_f32: CUfunction = std::ptr::null_mut();
            let mut fn_rmsnorm_heads_f32: CUfunction = std::ptr::null_mut();
            let mut fn_rope_f32: CUfunction = std::ptr::null_mut();
            let mut fn_rope_f32_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_f16: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_f16_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16_batch: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16_decode_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16_decode_split_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_prefill_tc_f16: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_q8: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_q8_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q8_batch: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q8_decode_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q8_decode_split_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_decode_reduce: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_prefill_tc_q8: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_f16_paged: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_q8_paged: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16_paged: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q8_paged: CUfunction = std::ptr::null_mut();
            let mut fn_add_inplace_f32: CUfunction = std::ptr::null_mut();
            let mut fn_add_bias_f32: CUfunction = std::ptr::null_mut();
            let mut fn_swiglu_inplace_f32: CUfunction = std::ptr::null_mut();

            let rc = cu_module_get_function(
                &mut fn_matvec_f32,
                module,
                b"cipanion_matvec_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_f16,
                module,
                b"cipanion_matvec_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction f16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_bf16,
                module,
                b"cipanion_matvec_bf16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction bf16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_iq4_nl,
                module,
                b"cipanion_matvec_iq4_nl\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction iq4_nl failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_iq4_xs,
                module,
                b"cipanion_matvec_iq4_xs\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction iq4_xs failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_f32_to_f16,
                module,
                b"cipanion_f32_to_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction f32_to_f16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_quantize_f32_to_q8_1,
                module,
                b"cipanion_quantize_f32_to_q8_1\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction quantize_f32_to_q8_1 failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q4_k_dp4a,
                module,
                b"cipanion_matvec_q4_k_dp4a\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction matvec_q4_k_dp4a failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q6_k_dp4a,
                module,
                b"cipanion_matvec_q6_k_dp4a\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction matvec_q6_k_dp4a failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_tc_gemm_f16,
                module,
                b"cipanion_tc_gemm_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction tc_gemm_f16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_tc_gemm_f16_smem,
                module,
                b"cipanion_tc_gemm_f16_smem\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction tc_gemm_f16_smem failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_tc_gemm_f16_acc_smem,
                module,
                b"cipanion_tc_gemm_f16_acc_smem\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction tc_gemm_f16_acc_smem failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_prefill_tc_f16,
                module,
                b"cipanion_flash_attn_prefill_tc_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_prefill_tc_f16 failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_prefill_tc_q8,
                module,
                b"cipanion_flash_attn_prefill_tc_q8\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_prefill_tc_q8 failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_dequant_q4_k_to_f16,
                module,
                b"cipanion_dequant_q4_k_to_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction dequant_q4_k_to_f16 failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_dequant_q6_k_to_f16,
                module,
                b"cipanion_dequant_q6_k_to_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction dequant_q6_k_to_f16 failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_dequant_q8_0_to_f16,
                module,
                b"cipanion_dequant_q8_0_to_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction dequant_q8_0_to_f16 failed: {rc}"
                ));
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
            let rc = cu_module_get_function(
                &mut fn_matvec_q5_0,
                module,
                b"cipanion_matvec_q5_0\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q5_0 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q5_1,
                module,
                b"cipanion_matvec_q5_1\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q5_1 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q4_k,
                module,
                b"cipanion_matvec_q4_k\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q4_k failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q5_k,
                module,
                b"cipanion_matvec_q5_k\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q5_k failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q6_k,
                module,
                b"cipanion_matvec_q6_k\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q6_k failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matmul_q4_k_b8,
                module,
                b"cipanion_matmul_q4_k_b8\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction matmul_q4_k_b8 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matmul_q4_k_b16,
                module,
                b"cipanion_matmul_q4_k_b16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction matmul_q4_k_b16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matmul_q6_k_b8,
                module,
                b"cipanion_matmul_q6_k_b8\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction matmul_q6_k_b8 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matmul_q6_k_b16,
                module,
                b"cipanion_matmul_q6_k_b16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction matmul_q6_k_b16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_f32,
                module,
                b"cipanion_flash_attn_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction flash_attn_f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_f16,
                module,
                b"cipanion_flash_attn_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction flash_attn_f16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_nextgen_f16,
                module,
                b"cipanion_flash_attn_nextgen_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_nextgen_f16 failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_rmsnorm_f32,
                module,
                b"cipanion_rmsnorm_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction rmsnorm_f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_rmsnorm_heads_f32,
                module,
                b"cipanion_rmsnorm_heads_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction rmsnorm_heads_f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_rope_f32,
                module,
                b"cipanion_rope_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction rope_f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_rope_f32_dpos,
                module,
                b"cipanion_rope_f32_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction rope_f32_dpos failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_kv_append_f16,
                module,
                b"cipanion_kv_append_f16\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction kv_append_f16 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_kv_append_f16_dpos,
                module,
                b"cipanion_kv_append_f16_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction kv_append_f16_dpos failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_f16_batch,
                module,
                b"cipanion_flash_attn_f16_batch\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_f16_batch failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_f16_decode_dpos,
                module,
                b"cipanion_flash_attn_f16_decode_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_f16_decode_dpos failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_f16_decode_split_dpos,
                module,
                b"cipanion_flash_attn_f16_decode_split_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_f16_decode_split_dpos failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_kv_append_q8,
                module,
                b"cipanion_kv_append_q8\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction kv_append_q8 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_kv_append_q8_dpos,
                module,
                b"cipanion_kv_append_q8_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction kv_append_q8_dpos failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_q8_batch,
                module,
                b"cipanion_flash_attn_q8_batch\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_q8_batch failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_q8_decode_dpos,
                module,
                b"cipanion_flash_attn_q8_decode_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_q8_decode_dpos failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_q8_decode_split_dpos,
                module,
                b"cipanion_flash_attn_q8_decode_split_dpos\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_q8_decode_split_dpos failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_decode_reduce,
                module,
                b"cipanion_flash_attn_decode_reduce\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_decode_reduce failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_kv_append_f16_paged,
                module,
                b"cipanion_kv_append_f16_paged\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction kv_append_f16_paged failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_kv_append_q8_paged,
                module,
                b"cipanion_kv_append_q8_paged\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction kv_append_q8_paged failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_f16_paged,
                module,
                b"cipanion_flash_attn_f16_paged\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_f16_paged failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_flash_attn_q8_paged,
                module,
                b"cipanion_flash_attn_q8_paged\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction flash_attn_q8_paged failed: {rc}"
                ));
            }
            let rc = cu_module_get_function(
                &mut fn_add_inplace_f32,
                module,
                b"cipanion_add_inplace_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction add_inplace_f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_add_bias_f32,
                module,
                b"cipanion_add_bias_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction add_bias_f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_swiglu_inplace_f32,
                module,
                b"cipanion_swiglu_inplace_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!(
                    "cuModuleGetFunction swiglu_inplace_f32 failed: {rc}"
                ));
            }

            let mut stream: CUstream = std::ptr::null_mut();
            let rc = cu_stream_create(&mut stream, 1); // CU_STREAM_NON_BLOCKING
            if rc != CUDA_SUCCESS {
                stream = std::ptr::null_mut();
            }
            let mut copy_stream: CUstream = std::ptr::null_mut();
            let rc_cp_s = cu_stream_create(&mut copy_stream, 1); // CU_STREAM_NON_BLOCKING async DMA
            if rc_cp_s != CUDA_SUCCESS {
                copy_stream = std::ptr::null_mut();
            }

            let mut fn_matvec_q4_1: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_mxfp4: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q2_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q3_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_tq1_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_tq2_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq2_xxs: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq2_xs: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq2_s: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq3_xxs: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq3_s: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq1_s: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq1_m: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q2_k_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q3_k_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq4_xs_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_mxfp4_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq2_xxs_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq2_xs_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq2_s_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq3_xxs_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq3_s_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq1_s_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq1_m_to_f16: CUfunction = std::ptr::null_mut();

            let lowbit_entries: [(&[u8], &mut CUfunction); 24] = [
                (b"cipanion_matvec_q4_1\0", &mut fn_matvec_q4_1),
                (b"cipanion_matvec_mxfp4\0", &mut fn_matvec_mxfp4),
                (b"cipanion_matvec_q2_k\0", &mut fn_matvec_q2_k),
                (b"cipanion_matvec_q3_k\0", &mut fn_matvec_q3_k),
                (b"cipanion_matvec_tq1_0\0", &mut fn_matvec_tq1_0),
                (b"cipanion_matvec_tq2_0\0", &mut fn_matvec_tq2_0),
                (b"cipanion_matvec_iq2_xxs\0", &mut fn_matvec_iq2_xxs),
                (b"cipanion_matvec_iq2_xs\0", &mut fn_matvec_iq2_xs),
                (b"cipanion_matvec_iq2_s\0", &mut fn_matvec_iq2_s),
                (b"cipanion_matvec_iq3_xxs\0", &mut fn_matvec_iq3_xxs),
                (b"cipanion_matvec_iq3_s\0", &mut fn_matvec_iq3_s),
                (b"cipanion_matvec_iq1_s\0", &mut fn_matvec_iq1_s),
                (b"cipanion_matvec_iq1_m\0", &mut fn_matvec_iq1_m),
                (b"cipanion_dequant_q2_k_to_f16\0", &mut fn_dequant_q2_k_to_f16),
                (b"cipanion_dequant_q3_k_to_f16\0", &mut fn_dequant_q3_k_to_f16),
                (b"cipanion_dequant_iq4_xs_to_f16\0", &mut fn_dequant_iq4_xs_to_f16),
                (b"cipanion_dequant_mxfp4_to_f16\0", &mut fn_dequant_mxfp4_to_f16),
                (b"cipanion_dequant_iq2_xxs_to_f16\0", &mut fn_dequant_iq2_xxs_to_f16),
                (b"cipanion_dequant_iq2_xs_to_f16\0", &mut fn_dequant_iq2_xs_to_f16),
                (b"cipanion_dequant_iq2_s_to_f16\0", &mut fn_dequant_iq2_s_to_f16),
                (b"cipanion_dequant_iq3_xxs_to_f16\0", &mut fn_dequant_iq3_xxs_to_f16),
                (b"cipanion_dequant_iq3_s_to_f16\0", &mut fn_dequant_iq3_s_to_f16),
                (b"cipanion_dequant_iq1_s_to_f16\0", &mut fn_dequant_iq1_s_to_f16),
                (b"cipanion_dequant_iq1_m_to_f16\0", &mut fn_dequant_iq1_m_to_f16),
            ];
            for (name_nul, dst_fn) in lowbit_entries {
                let rc = cu_module_get_function(dst_fn, module_lowbit, name_nul.as_ptr());
                if rc != CUDA_SUCCESS {
                    let label = String::from_utf8_lossy(&name_nul[..name_nul.len() - 1]);
                    return Err(format!("cuModuleGetFunction {label} failed: {rc}"));
                }
            }

            let mut fn_dn_zero_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_split_q_gate_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_mul_sigmoid_inplace_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_split_2d_rows_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_beta_decay_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_conv1d_silu_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_l2_norm_qk_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_step_f32: CUfunction = std::ptr::null_mut();
            let mut fn_dn_gated_rmsnorm_silu_f32: CUfunction = std::ptr::null_mut();
            let mut fn_moe_axpy_inplace_f32: CUfunction = std::ptr::null_mut();
            let mut fn_moe_gather_rows_f32: CUfunction = std::ptr::null_mut();
            let mut fn_moe_scatter_axpy_rows_f32: CUfunction = std::ptr::null_mut();
            let deltanet_entries: [(&[u8], &mut CUfunction); 12] = [
                (b"cipanion_zero_f32\0", &mut fn_dn_zero_f32),
                (b"cipanion_split_q_gate_f32\0", &mut fn_dn_split_q_gate_f32),
                (b"cipanion_mul_sigmoid_inplace_f32\0", &mut fn_dn_mul_sigmoid_inplace_f32),
                (b"cipanion_split_2d_rows_f32\0", &mut fn_dn_split_2d_rows_f32),
                (b"cipanion_deltanet_beta_decay_f32\0", &mut fn_dn_beta_decay_f32),
                (b"cipanion_deltanet_conv1d_silu_f32\0", &mut fn_dn_conv1d_silu_f32),
                (b"cipanion_deltanet_l2_norm_qk_f32\0", &mut fn_dn_l2_norm_qk_f32),
                (b"cipanion_gated_deltanet_step_f32\0", &mut fn_dn_step_f32),
                (b"cipanion_gated_rmsnorm_silu_f32\0", &mut fn_dn_gated_rmsnorm_silu_f32),
                (b"cipanion_axpy_inplace_f32\0", &mut fn_moe_axpy_inplace_f32),
                (b"cipanion_gather_rows_f32\0", &mut fn_moe_gather_rows_f32),
                (b"cipanion_scatter_axpy_rows_f32\0", &mut fn_moe_scatter_axpy_rows_f32),
            ];
            for (name_nul, dst_fn) in deltanet_entries {
                let rc = cu_module_get_function(dst_fn, module_deltanet, name_nul.as_ptr());
                if rc != CUDA_SUCCESS {
                    let label = String::from_utf8_lossy(&name_nul[..name_nul.len() - 1]);
                    return Err(format!("cuModuleGetFunction {label} failed: {rc}"));
                }
            }

            let mut fn_matvec_q8_0_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_0_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_0_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_k_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq4_nl_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_iq4_xs_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_mxfp4_dp4a: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q4_0_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q5_0_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_iq4_nl_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_q5_k_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_dequant_bf16_to_f16: CUfunction = std::ptr::null_mut();
            let mut fn_geglu_inplace_f32: CUfunction = std::ptr::null_mut();
            let mut fn_softcap_inplace_f32: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16_batch_ext: CUfunction = std::ptr::null_mut();
            let mut fn_moe_topk_route_f32: CUfunction = std::ptr::null_mut();
            let quant_fast_entries: [(&[u8], &mut CUfunction); 16] = [
                (b"cipanion_matvec_q8_0_dp4a\0", &mut fn_matvec_q8_0_dp4a),
                (b"cipanion_matvec_q4_0_dp4a\0", &mut fn_matvec_q4_0_dp4a),
                (b"cipanion_matvec_q5_0_dp4a\0", &mut fn_matvec_q5_0_dp4a),
                (b"cipanion_matvec_q5_k_dp4a\0", &mut fn_matvec_q5_k_dp4a),
                (b"cipanion_matvec_iq4_nl_dp4a\0", &mut fn_matvec_iq4_nl_dp4a),
                (b"cipanion_matvec_iq4_xs_dp4a\0", &mut fn_matvec_iq4_xs_dp4a),
                (b"cipanion_matvec_mxfp4_dp4a\0", &mut fn_matvec_mxfp4_dp4a),
                (b"cipanion_dequant_q4_0_to_f16\0", &mut fn_dequant_q4_0_to_f16),
                (b"cipanion_dequant_q5_0_to_f16\0", &mut fn_dequant_q5_0_to_f16),
                (b"cipanion_dequant_iq4_nl_to_f16\0", &mut fn_dequant_iq4_nl_to_f16),
                (b"cipanion_dequant_q5_k_to_f16\0", &mut fn_dequant_q5_k_to_f16),
                (b"cipanion_dequant_bf16_to_f16\0", &mut fn_dequant_bf16_to_f16),
                (b"cipanion_geglu_inplace_f32\0", &mut fn_geglu_inplace_f32),
                (b"cipanion_softcap_inplace_f32\0", &mut fn_softcap_inplace_f32),
                (b"cipanion_flash_attn_f16_batch_ext\0", &mut fn_flash_attn_f16_batch_ext),
                (b"cipanion_moe_topk_route_f32\0", &mut fn_moe_topk_route_f32),
            ];
            for (name_nul, dst_fn) in quant_fast_entries {
                let rc = cu_module_get_function(dst_fn, module_quant_fast, name_nul.as_ptr());
                if rc != CUDA_SUCCESS {
                    let label = String::from_utf8_lossy(&name_nul[..name_nul.len() - 1]);
                    return Err(format!("cuModuleGetFunction {label} failed: {rc}"));
                }
            }

            let mut module_hpc: CUmodule = std::ptr::null_mut();
            let mut hpc_err_log = [0u8; 2048];
            let mut hpc_opts: [u32; 2] = [5, 6];
            let mut hpc_opt_vals: [*mut c_void; 2] = [
                hpc_err_log.as_mut_ptr() as *mut c_void,
                2048usize as *mut c_void,
            ];
            let rc_hpc = cu_module_load_data_ex(
                &mut module_hpc,
                crate::cuda_hpc_ptx::CIPANION_HPC_CUDA_PTX.as_ptr(),
                2,
                hpc_opts.as_mut_ptr(),
                hpc_opt_vals.as_mut_ptr(),
            );
            if rc_hpc != CUDA_SUCCESS || module_hpc.is_null() {
                let log_end = hpc_err_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(hpc_err_log.len());
                let log_str = String::from_utf8_lossy(&hpc_err_log[..log_end]);
                return Err(format!("cuModuleLoadDataEx (hpc) failed: rc={rc_hpc}, log={log_str}"));
            }

            let mut fn_rmsnorm_q8_1_f32: CUfunction = std::ptr::null_mut();
            let mut fn_add_rmsnorm_q8_1_f32: CUfunction = std::ptr::null_mut();
            let mut fn_swiglu_q8_1_f32: CUfunction = std::ptr::null_mut();
            let mut fn_argmax_f32_stage1: CUfunction = std::ptr::null_mut();
            let mut fn_argmax_f32_stage2: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_q4_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_q4_batch: CUfunction = std::ptr::null_mut();
            let mut fn_kv_append_q4_paged: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q4_decode_split_dpos: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_decode_reduce_wht: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q4_batch: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_q4_paged: CUfunction = std::ptr::null_mut();
            let hpc_entries: [(&[u8], &mut CUfunction); 12] = [
                (b"cipanion_rmsnorm_q8_1_f32\0", &mut fn_rmsnorm_q8_1_f32),
                (b"cipanion_add_rmsnorm_q8_1_f32\0", &mut fn_add_rmsnorm_q8_1_f32),
                (b"cipanion_swiglu_q8_1_f32\0", &mut fn_swiglu_q8_1_f32),
                (b"cipanion_argmax_f32_stage1\0", &mut fn_argmax_f32_stage1),
                (b"cipanion_argmax_f32_stage2\0", &mut fn_argmax_f32_stage2),
                (b"cipanion_kv_append_q4_dpos\0", &mut fn_kv_append_q4_dpos),
                (b"cipanion_kv_append_q4_batch\0", &mut fn_kv_append_q4_batch),
                (b"cipanion_kv_append_q4_paged\0", &mut fn_kv_append_q4_paged),
                (b"cipanion_flash_attn_q4_decode_split_dpos\0", &mut fn_flash_attn_q4_decode_split_dpos),
                (b"cipanion_flash_attn_decode_reduce_wht\0", &mut fn_flash_attn_decode_reduce_wht),
                (b"cipanion_flash_attn_q4_batch\0", &mut fn_flash_attn_q4_batch),
                (b"cipanion_flash_attn_q4_paged\0", &mut fn_flash_attn_q4_paged),
            ];
            for (name_nul, dst_fn) in hpc_entries {
                let rc = cu_module_get_function(dst_fn, module_hpc, name_nul.as_ptr());
                if rc != CUDA_SUCCESS {
                    let label = String::from_utf8_lossy(&name_nul[..name_nul.len() - 1]);
                    return Err(format!("cuModuleGetFunction {label} failed: {rc}"));
                }
            }

            let iq_blob = crate::cuda_lowbit_ptx::pack_iq_tables_blob();
            let mut d_iq_tables: CUdeviceptr = 0;
            let rc_iq = cu_mem_alloc(&mut d_iq_tables, iq_blob.len());
            if rc_iq != CUDA_SUCCESS || d_iq_tables == 0 {
                return Err(format!("cuMemAlloc d_iq_tables failed: {rc_iq}"));
            }
            let rc_cp = cu_memcpy_htod_async(
                d_iq_tables,
                iq_blob.as_ptr() as *const c_void,
                iq_blob.len(),
                stream,
            );
            if rc_cp != CUDA_SUCCESS {
                return Err(format!("cuMemcpyHtoDAsync d_iq_tables failed: {rc_cp}"));
            }
            let _ = cu_stream_synchronize(stream);

            // Query live free VRAM via `cuMemGetInfo` and reserve adaptive headroom (higher on
            // Windows WDDM desktop GPUs to avoid silent GDDR->system-RAM spill over PCIe).
            let mut free_mem = 0usize;
            let mut live_total_mem = total_mem;
            let vram_cache_budget = if let Some(get_info) = cu_mem_get_info
                && get_info(&mut free_mem, &mut live_total_mem) == CUDA_SUCCESS
                && free_mem > 0
            {
                let reserve = compute_adaptive_vram_reserve(
                    free_mem,
                    live_total_mem,
                    0,
                    cfg!(target_os = "windows"),
                );
                let safe_free = free_mem.saturating_sub(reserve);
                ((safe_free as f64) * 0.96) as usize
            } else {
                ((total_mem as f64) * 0.72) as usize
            };
            let pinned_bank = PinnedHostBank::new(
                context,
                cu_ctx_set_current,
                cu_mem_host_register,
                cu_mem_host_unregister,
            );
            let workspace = DeviceWorkspace {
                stream,
                copy_stream,
                vram_cache_budget,
                pinned_bank: Some(Arc::clone(&pinned_bank)),
                ..DeviceWorkspace::default()
            };

            Ok(Self {
                device_name,
                vram_total_bytes: total_mem as u64,
                device: dev,
                context,
                module,
                module_lowbit,
                module_deltanet,
                module_quant_fast,
                module_hpc,
                d_iq_tables,
                fn_matvec_f32,
                fn_matvec_f16,
                fn_matvec_bf16,
                fn_matvec_q8_0,
                fn_matvec_q4_0,
                fn_matvec_q5_0,
                fn_matvec_q5_1,
                fn_matvec_q4_k,
                fn_matvec_q5_k,
                fn_matvec_q6_k,
                fn_matvec_iq4_nl,
                fn_matvec_iq4_xs,
                fn_matvec_q4_1,
                fn_matvec_mxfp4,
                fn_matvec_q2_k,
                fn_matvec_q3_k,
                fn_matvec_tq1_0,
                fn_matvec_tq2_0,
                fn_matvec_iq2_xxs,
                fn_matvec_iq2_xs,
                fn_matvec_iq2_s,
                fn_matvec_iq3_xxs,
                fn_matvec_iq3_s,
                fn_matvec_iq1_s,
                fn_matvec_iq1_m,
                fn_f32_to_f16,
                fn_quantize_f32_to_q8_1,
                fn_matvec_q4_k_dp4a,
                fn_matvec_q6_k_dp4a,
                fn_matvec_q8_0_dp4a,
                fn_matvec_q4_0_dp4a,
                fn_matvec_q5_0_dp4a,
                fn_matvec_q5_k_dp4a,
                fn_matvec_iq4_nl_dp4a,
                fn_matvec_iq4_xs_dp4a,
                fn_matvec_mxfp4_dp4a,
                fn_tc_gemm_f16,
                fn_tc_gemm_f16_smem,
                fn_tc_gemm_f16_acc_smem,
                use_tc_fp16_acc: std::env::var("CIPANION_CUDA_TC_FP32").as_deref() != Ok("1"),
                fn_dequant_q4_k_to_f16,
                fn_dequant_q6_k_to_f16,
                fn_dequant_q8_0_to_f16,
                fn_dequant_q4_0_to_f16,
                fn_dequant_q5_0_to_f16,
                fn_dequant_iq4_nl_to_f16,
                fn_dequant_q5_k_to_f16,
                fn_dequant_bf16_to_f16,
                fn_dequant_q2_k_to_f16,
                fn_dequant_q3_k_to_f16,
                fn_dequant_iq4_xs_to_f16,
                fn_dequant_mxfp4_to_f16,
                fn_dequant_iq2_xxs_to_f16,
                fn_dequant_iq2_xs_to_f16,
                fn_dequant_iq2_s_to_f16,
                fn_dequant_iq3_xxs_to_f16,
                fn_dequant_iq3_s_to_f16,
                fn_dequant_iq1_s_to_f16,
                fn_dequant_iq1_m_to_f16,
                fn_matmul_q4_k_b8,
                fn_matmul_q4_k_b16,
                fn_matmul_q6_k_b8,
                fn_matmul_q6_k_b16,
                fn_flash_attn_f32,
                fn_flash_attn_f16,
                fn_flash_attn_nextgen_f16,
                fn_rmsnorm_f32,
                fn_rmsnorm_heads_f32,
                fn_rope_f32,
                fn_rope_f32_dpos,
                fn_kv_append_f16,
                fn_kv_append_f16_dpos,
                fn_flash_attn_f16_batch,
                fn_flash_attn_f16_decode_dpos,
                fn_flash_attn_f16_decode_split_dpos,
                fn_flash_attn_prefill_tc_f16,
                fn_kv_append_q8,
                fn_kv_append_q8_dpos,
                fn_flash_attn_q8_batch,
                fn_flash_attn_q8_decode_dpos,
                fn_flash_attn_q8_decode_split_dpos,
                fn_flash_attn_decode_reduce,
                fn_flash_attn_prefill_tc_q8,
                fn_kv_append_f16_paged,
                fn_kv_append_q8_paged,
                fn_flash_attn_f16_paged,
                fn_flash_attn_q8_paged,
                fn_add_inplace_f32,
                fn_add_bias_f32,
                fn_swiglu_inplace_f32,
                fn_dn_zero_f32,
                fn_dn_split_q_gate_f32,
                fn_dn_mul_sigmoid_inplace_f32,
                fn_dn_split_2d_rows_f32,
                fn_dn_beta_decay_f32,
                fn_dn_conv1d_silu_f32,
                fn_dn_l2_norm_qk_f32,
                fn_dn_step_f32,
                fn_dn_gated_rmsnorm_silu_f32,
                fn_moe_axpy_inplace_f32,
                fn_moe_gather_rows_f32,
                fn_moe_scatter_axpy_rows_f32,
                fn_geglu_inplace_f32,
                fn_softcap_inplace_f32,
                fn_flash_attn_f16_batch_ext,
                fn_moe_topk_route_f32,
                fn_rmsnorm_q8_1_f32,
                fn_add_rmsnorm_q8_1_f32,
                fn_swiglu_q8_1_f32,
                fn_argmax_f32_stage1,
                fn_argmax_f32_stage2,
                fn_kv_append_q4_dpos,
                fn_kv_append_q4_batch,
                fn_kv_append_q4_paged,
                fn_flash_attn_q4_decode_split_dpos,
                fn_flash_attn_decode_reduce_wht,
                fn_flash_attn_q4_batch,
                fn_flash_attn_q4_paged,
                fns: CudaDriverFns {
                    cu_ctx_set_current,
                    cu_mem_get_info,
                    cu_module_unload,
                    cu_primary_ctx_release,
                    cu_mem_alloc,
                    cu_mem_free,
                    cu_mem_alloc_host,
                    cu_mem_free_host,
                    cu_event_create,
                    cu_event_record,
                    cu_event_synchronize,
                    cu_event_destroy,
                    cu_memcpy_htod_async,
                    cu_memcpy_dtoh_async,
                    cu_memcpy_dtod_async,
                    cu_stream_wait_event,
                    cu_stream_synchronize,
                    cu_stream_destroy,
                    cu_launch_kernel,
                    cu_stream_begin_capture,
                    cu_stream_end_capture,
                    cu_graph_instantiate_with_flags,
                    cu_graph_launch,
                    cu_graph_exec_destroy,
                    cu_graph_destroy,
                },
                dispatch_warps_per_cta: AtomicU32::new(4),
                dispatch_prefer_dp4a: AtomicBool::new(true),
                dispatch_tc_min_batch: AtomicUsize::new(32),
                dispatch_tc_strip_mib: AtomicUsize::new(32),
                cublaslt_gemm_launches: AtomicU64::new(0),
                pinned_bank,
                workspace: Mutex::new(workspace),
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

    /// Returns the currently active CUDA dispatch configuration (block warps, dp4a, Tensor Core thresholds).
    #[inline]
    pub fn dispatch_config(&self) -> CudaDispatchConfig {
        CudaDispatchConfig {
            matvec_warps_per_cta: self.dispatch_warps_per_cta(),
            prefer_dp4a: self.prefer_dp4a(),
            tc_min_batch: self.tc_min_batch(),
            tc_strip_mib: self.dispatch_tc_strip_mib.load(Ordering::Relaxed).clamp(8, 128),
        }
    }

    /// Updates CUDA kernel dispatch geometry & Tensor Core strip thresholds dynamically.
    pub fn set_dispatch_config(&self, cfg: CudaDispatchConfig) {
        let warps = match cfg.matvec_warps_per_cta {
            0..=2 => 2,
            3..=5 => 4,
            _ => 8,
        };
        self.dispatch_warps_per_cta.store(warps, Ordering::Relaxed);
        self.dispatch_prefer_dp4a.store(cfg.prefer_dp4a, Ordering::Relaxed);
        self.dispatch_tc_min_batch
            .store(cfg.tc_min_batch.clamp(16, 64), Ordering::Relaxed);
        self.dispatch_tc_strip_mib
            .store(cfg.tc_strip_mib.clamp(8, 128), Ordering::Relaxed);
    }

    #[inline]
    fn dispatch_warps_per_cta(&self) -> u32 {
        match self.dispatch_warps_per_cta.load(Ordering::Relaxed) {
            2 => 2,
            8 => 8,
            _ => 4,
        }
    }

    #[inline]
    fn prefer_dp4a(&self) -> bool {
        self.dispatch_prefer_dp4a.load(Ordering::Relaxed)
    }

    #[inline]
    fn tc_min_batch(&self) -> usize {
        self.dispatch_tc_min_batch.load(Ordering::Relaxed).clamp(16, 64)
    }

    #[inline]
    fn tc_strip_bytes(&self) -> usize {
        self.dispatch_tc_strip_mib
            .load(Ordering::Relaxed)
            .clamp(8, 128)
            * 1024
            * 1024
    }

    /// Runs a real on-GPU micro-benchmark under `cfg` on an isolated temporary VRAM weight allocation
    /// (without mutating `vram_cache`), returning `(effective_gbps, elapsed_ms)`.
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_matvec_config(
        &self,
        cfg: CudaDispatchConfig,
        weight_type: GgmlType,
        weight_bytes: &[u8],
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        iters: usize,
    ) -> Result<(f64, f64)> {
        if n_rows == 0 || n_cols == 0 || x.len() != n_cols || iters == 0 {
            return Err(ComputeError::InvalidConfig(
                "invalid dimensions for benchmark_matvec_config",
            ));
        }
        let stride = row_byte_size(weight_type, n_cols)?;
        if weight_bytes.len() != n_rows * stride || !self.supports_type(weight_type) {
            return Err(ComputeError::InvalidConfig(
                "unsupported type or buffer length for benchmark_matvec_config",
            ));
        }
        let prev_cfg = self.dispatch_config();
        self.set_dispatch_config(cfg);

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut d_w_bench: CUdeviceptr = 0;

        let res = unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in benchmark_matvec_config",
                ))
            } else {
                let x_bytes = std::mem::size_of_val(x);
                let y_bytes = n_rows * std::mem::size_of::<f32>();
                if ws.x_cap < x_bytes {
                    if ws.d_x != 0 {
                        let _ = (self.fns.cu_mem_free)(ws.d_x);
                        ws.d_x = 0;
                        ws.x_cap = 0;
                    }
                    let alloc_len = x_bytes.next_multiple_of(4096);
                    if (self.fns.cu_mem_alloc)(&mut ws.d_x, alloc_len) != CUDA_SUCCESS {
                        self.set_dispatch_config(prev_cfg);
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
                        self.set_dispatch_config(prev_cfg);
                        return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_y failed"));
                    }
                    ws.y_cap = alloc_len;
                }
                if (self.fns.cu_mem_alloc)(&mut d_w_bench, weight_bytes.len().max(16))
                    != CUDA_SUCCESS
                {
                    Err(ComputeError::InvalidConfig(
                        "CUDA cuMemAlloc bench weight failed",
                    ))
                } else if (self.fns.cu_memcpy_htod_async)(
                    d_w_bench,
                    weight_bytes.as_ptr() as *const c_void,
                    weight_bytes.len(),
                    ws.stream,
                ) != CUDA_SUCCESS
                    || (self.fns.cu_memcpy_htod_async)(
                        ws.d_x,
                        x.as_ptr() as *const c_void,
                        x_bytes,
                        ws.stream,
                    ) != CUDA_SUCCESS
                {
                    Err(ComputeError::InvalidConfig(
                        "CUDA HtoD failed in benchmark_matvec_config",
                    ))
                } else {
                    let d_x_q8_1 = if cfg.prefer_dp4a && Self::supports_dp4a_cols(weight_type, n_cols)
                    {
                        let q8_bytes = (n_cols / 32).saturating_mul(36);
                        let stream = ws.stream;
                        let res_s = &mut ws.resident;
                        if Self::ensure_device_buf(
                            &self.fns,
                            stream,
                            &mut res_s.d_x_q8_1,
                            &mut res_s.x_q8_1_cap,
                            q8_bytes,
                            4096,
                        )
                        .is_ok()
                        {
                            let xq8 = res_s.d_x_q8_1;
                            self.launch_quantize_q8_1(stream, ws.d_x, xq8, n_cols)?;
                            Some(xq8)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    // Warmup pass
                    self.launch_device_matmul_ex(
                        ws.stream,
                        d_w_bench,
                        weight_type,
                        ws.d_x,
                        ws.d_y,
                        n_rows,
                        n_cols,
                        1,
                        None,
                        false,
                        d_x_q8_1,
                    )?;
                    let _ = (self.fns.cu_stream_synchronize)(ws.stream);

                    let t0 = Instant::now();
                    for _ in 0..iters {
                        self.launch_device_matmul_ex(
                            ws.stream,
                            d_w_bench,
                            weight_type,
                            ws.d_x,
                            ws.d_y,
                            n_rows,
                            n_cols,
                            1,
                            None,
                            false,
                            d_x_q8_1,
                        )?;
                    }
                    if (self.fns.cu_stream_synchronize)(ws.stream) != CUDA_SUCCESS {
                        Err(ComputeError::InvalidConfig(
                            "CUDA cuStreamSynchronize failed in benchmark_matvec_config",
                        ))
                    } else {
                        let dt = t0.elapsed().as_secs_f64().max(1e-7);
                        let total_bytes = (weight_bytes.len() + x_bytes) as f64 * (iters as f64);
                        let gbps = total_bytes / dt / 1e9;
                        Ok((gbps, dt * 1000.0))
                    }
                }
            }
        };

        if d_w_bench != 0 {
            unsafe {
                let _ = (self.fns.cu_mem_free)(d_w_bench);
            }
        }
        self.set_dispatch_config(prev_cfg);
        res
    }

    /// Uploads and pins a hot MoE expert's tensor pack (`gate`, `up`, `down`) into a single
    /// 256-byte-aligned persistent CUDA VRAM buffer (`PackedMoeVramSlab`) within `max_moe_vram_budget`.
    /// Eliminates per-token HtoD weight copies for promoted `VramHot` experts.
    pub fn pin_packed_moe_expert(
        &self,
        layer_idx: u32,
        expert_id: u32,
        tensors: &[&[u8]],
        max_moe_vram_budget: usize,
    ) -> Result<bool> {
        self.pin_packed_moe_expert_internal(layer_idx, expert_id, tensors, None, max_moe_vram_budget)
    }

    /// Uploads and pins a hot MoE expert with typed projection metadata (`gate`, `up`, `down`)
    /// enabling O(1) zero-hash direct VRAM dispatch (`gpu_try_accumulate_packed_moe_expert_resident`).
    pub fn pin_packed_moe_expert_typed(
        &self,
        layer_idx: u32,
        expert_id: u32,
        gate: Option<GpuMatrixRef<'_>>,
        up: GpuMatrixRef<'_>,
        down: GpuMatrixRef<'_>,
        max_moe_vram_budget: usize,
    ) -> Result<bool> {
        let mut slices: Vec<&[u8]> = Vec::with_capacity(3);
        if let Some(g) = gate {
            slices.push(g.bytes);
        }
        slices.push(up.bytes);
        slices.push(down.bytes);
        let typed = (
            gate.map(|g| (g.ggml_type, g.n_rows)),
            (up.ggml_type, up.n_rows),
            (down.ggml_type, down.n_rows),
        );
        self.pin_packed_moe_expert_internal(
            layer_idx,
            expert_id,
            &slices,
            Some(typed),
            max_moe_vram_budget,
        )
    }

    #[allow(clippy::type_complexity)]
    fn pin_packed_moe_expert_internal(
        &self,
        layer_idx: u32,
        expert_id: u32,
        tensors: &[&[u8]],
        typed: Option<(Option<(GgmlType, usize)>, (GgmlType, usize), (GgmlType, usize))>,
        max_moe_vram_budget: usize,
    ) -> Result<bool> {
        let key_id = (layer_idx, expert_id);
        let non_empty: Vec<&[u8]> = tensors.iter().copied().filter(|s| !s.is_empty()).collect();
        if non_empty.is_empty() || max_moe_vram_budget == 0 {
            return Ok(false);
        }

        let mut offsets = Vec::with_capacity(non_empty.len());
        let mut cursor = 0usize;
        for slice in &non_empty {
            cursor = cursor.next_multiple_of(256);
            offsets.push(cursor);
            cursor = cursor.saturating_add(slice.len());
        }
        let total_bytes = cursor.max(16);
        if total_bytes > max_moe_vram_budget {
            return Ok(false);
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = ws.packed_moe_slabs.get_mut(&key_id) {
            if let Some((gm, um, dm)) = typed
                && existing.up.is_none()
            {
                let mut idx = 0usize;
                if let Some((gt, gr)) = gm
                    && idx < offsets.len()
                {
                    existing.gate = Some((existing.base_ptr + offsets[idx] as u64, gt, gr));
                    idx += 1;
                }
                if idx < offsets.len() {
                    existing.up = Some((existing.base_ptr + offsets[idx] as u64, um.0, um.1));
                    idx += 1;
                }
                if idx < offsets.len() {
                    existing.down = Some((existing.base_ptr + offsets[idx] as u64, dm.0, dm.1));
                }
            }
            return Ok(true);
        }
        if ws.packed_moe_bytes.saturating_add(total_bytes) > max_moe_vram_budget {
            return Ok(false);
        }

        if ws.vram_cache_bytes.saturating_add(total_bytes) > ws.vram_cache_budget {
            let needed = ws
                .vram_cache_bytes
                .saturating_add(total_bytes)
                .saturating_sub(ws.vram_cache_budget);
            unsafe {
                let _ = Self::evict_vram_cache_for_bytes(&self.fns, &mut ws, needed);
            }
            if ws.vram_cache_bytes.saturating_add(total_bytes) > ws.vram_cache_budget {
                return Ok(false);
            }
        }

        let mut staged = vec![0u8; total_bytes];
        for (&slice, &off) in non_empty.iter().zip(offsets.iter()) {
            staged[off..off + slice.len()].copy_from_slice(slice);
        }

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in pin_packed_moe_expert",
                ));
            }
            let mut base_ptr: CUdeviceptr = 0;
            if (self.fns.cu_mem_alloc)(&mut base_ptr, total_bytes) != CUDA_SUCCESS {
                return Ok(false);
            }
            if (self.fns.cu_memcpy_htod_async)(
                base_ptr,
                staged.as_ptr() as *const c_void,
                total_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
            {
                let _ = (self.fns.cu_mem_free)(base_ptr);
                return Err(ComputeError::InvalidConfig(
                    "CUDA HtoD failed in pin_packed_moe_expert",
                ));
            }
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);

            ws.vram_cache_tick = ws.vram_cache_tick.saturating_add(1);
            let tick = ws.vram_cache_tick;
            let mut sub_keys = Vec::with_capacity(non_empty.len());
            let mut accounted_bytes = 0usize;
            for (&slice, &off) in non_empty.iter().zip(offsets.iter()) {
                let cache_key = (slice.len(), weight_fingerprint_128(slice));
                if let Some(existing) = ws.vram_cache.get_mut(&cache_key) {
                    existing.pinned = true;
                    existing.last_tick = tick;
                    continue;
                }
                ws.vram_cache.insert(
                    cache_key,
                    VramCacheEntry {
                        ptr: base_ptr + off as u64,
                        bytes: slice.len(),
                        access_count: 1,
                        last_tick: tick,
                        pinned: true,
                        owns_allocation: false,
                    },
                );
                accounted_bytes = accounted_bytes.saturating_add(slice.len());
                sub_keys.push(cache_key);
            }
            let (mut gate_slot, mut up_slot, mut down_slot) = (None, None, None);
            if let Some((gm, um, dm)) = typed {
                let mut idx = 0usize;
                if let Some((gt, gr)) = gm
                    && idx < offsets.len()
                {
                    gate_slot = Some((base_ptr + offsets[idx] as u64, gt, gr));
                    idx += 1;
                }
                if idx < offsets.len() {
                    up_slot = Some((base_ptr + offsets[idx] as u64, um.0, um.1));
                    idx += 1;
                }
                if idx < offsets.len() {
                    down_slot = Some((base_ptr + offsets[idx] as u64, dm.0, dm.1));
                }
            }
            ws.vram_cache_bytes = ws.vram_cache_bytes.saturating_add(accounted_bytes);
            ws.packed_moe_bytes = ws.packed_moe_bytes.saturating_add(total_bytes);
            ws.packed_moe_slabs.insert(
                key_id,
                PackedMoeVramSlab {
                    base_ptr,
                    total_bytes,
                    sub_keys,
                    gate: gate_slot,
                    up: up_slot,
                    down: down_slot,
                },
            );
        }
        Ok(true)
    }

    /// Pre-warms a 2D weight matrix into `vram_cache` without executing compute.
    pub fn prewarm_weight(&self, w: GpuMatrixRef<'_>) -> Result<bool> {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Ok(false);
            }
            let ptr = Self::try_resolve_cached_weight_ptr(&self.fns, &mut ws, w)?;
            Ok(ptr.is_some())
        }
    }

    /// Pre-warms a 1D vector (`RMSNorm`, bias, `output_norm`) into `vram_cache`.
    pub fn prewarm_f32_vec(&self, v: GpuVectorRef<'_>) -> Result<bool> {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Ok(false);
            }
            let _ = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, v)?;
            Ok(Self::lookup_cached_f32_vec_only(&mut ws, v).is_some())
        }
    }

    /// Unpins and frees a previously pinned `PackedMoeVramSlab`, returning freed VRAM bytes.
    pub fn unpin_packed_moe_expert(&self, layer_idx: u32, expert_id: u32) -> usize {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(slab) = ws.packed_moe_slabs.remove(&(layer_idx, expert_id)) else {
            return 0;
        };
        unsafe {
            let _ = (self.fns.cu_ctx_set_current)(self.context);
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);
            Self::destroy_all_graphs(&self.fns, &mut ws.resident);
            for k in &slab.sub_keys {
                if let Some(entry) = ws.vram_cache.remove(k) {
                    ws.vram_cache_bytes = ws.vram_cache_bytes.saturating_sub(entry.bytes);
                }
            }
            if slab.base_ptr != 0 {
                let _ = (self.fns.cu_mem_free)(slab.base_ptr);
            }
        }
        ws.packed_moe_bytes = ws.packed_moe_bytes.saturating_sub(slab.total_bytes);
        slab.total_bytes
    }

    /// Returns `(pinned_packed_experts_count, pinned_packed_moe_vram_bytes)`.
    pub fn packed_moe_vram_stats(&self) -> (usize, usize) {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (ws.packed_moe_slabs.len(), ws.packed_moe_bytes)
    }

    /// Returns active GPU-resident / HPC runtime telemetry (`kv_mode`, CUDA Graph, Argmax, MoE, cluster).
    pub fn hpc_stats(&self) -> CudaHpcStats {
        let devices = Self::enumerate_devices();
        let total_cluster_vram_bytes: u64 = devices.iter().map(|d| d.total_vram_bytes).sum();
        let (
            pinned_host_bank_experts,
            pinned_host_bank_bytes,
            zero_copy_dma_hits,
            zero_copy_dma_bytes,
        ) = self.pinned_bank.stats();
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        CudaHpcStats {
            kv_mode: ws.resident.kv_mode.as_str(),
            graph_captures: ws.resident.graph_captures,
            graph_launches: ws.resident.graph_launches,
            argmax_graph_launches: ws.resident.argmax_graph_launches,
            fused_norm_q8_active: self.prefer_dp4a(),
            pinned_staging_active: !ws.resident.h_pinned_pos.is_null()
                && !ws.resident.h_pinned_argmax.is_null(),
            packed_moe_direct_hits: ws.packed_moe_direct_hits,
            packed_moe_experts: ws.packed_moe_slabs.len(),
            packed_moe_bytes: ws.packed_moe_bytes,
            gpu_count: devices.len().max(1),
            total_cluster_vram_bytes: total_cluster_vram_bytes.max(self.vram_total_bytes),
            nccl_available: crate::distributed::NcclProbe::probe().is_some(),
            cublaslt_available: crate::distributed::CublasLtProbe::probe().is_some(),
            cublaslt_gemm_launches: self.cublaslt_gemm_launches.load(Ordering::Relaxed),
            tp_size: 1,
            nccl_comm_active: false,
            pinned_host_bank_experts,
            pinned_host_bank_bytes,
            zero_copy_dma_hits,
            zero_copy_dma_bytes,
        }
    }

    /// Page-locks a host DDR5 buffer (`ptr`, `byte_len`) via `cuMemHostRegister_v2` so async PCIe
    /// DMA transfers directly from host RAM without CPU bounce copies. Returns `None` if unsupported.
    pub fn register_pinned_host_buffer(
        &self,
        ptr: *const u8,
        byte_len: usize,
    ) -> Option<PinnedHostRamGuard> {
        self.pinned_bank.register(ptr, byte_len)
    }

    /// Creates a type-erased RAII pinner closure compatible with
    /// `MoeExpertStore::attach_host_ram_pinner` for zero-copy host expert bank pinning.
    pub fn make_pinned_host_ram_pinner(&self) -> cipanion_io_streamer::HostRamPinFactory {
        let bank = Arc::clone(&self.pinned_bank);
        Arc::new(move |ptr, len| {
            bank.register(ptr, len)
                .map(|g| Box::new(g) as Box<dyn std::any::Any + Send + Sync>)
        })
    }

    /// Returns `(vram_cache_hits, vram_cache_misses, vram_resident_bytes)`.
    pub fn vram_cache_stats(&self) -> (u64, u64, usize) {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (
            ws.vram_cache_hits,
            ws.vram_cache_misses,
            ws.vram_cache_bytes,
        )
    }

    /// Returns `true` if `ty` has a compiled native PTX GPU kernel.
    #[inline]
    pub const fn supports_type(&self, ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::BF16
                | GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ1_S
                | GgmlType::IQ1_M
                | GgmlType::IQ2_XXS
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
                | GgmlType::TQ1_0
                | GgmlType::TQ2_0
                | GgmlType::MXFP4
        )
    }

    /// Executes hardware Tensor Core `wmma.mma.sync.aligned.m16n16k16` GEMM:
    /// `out_batch[M, N] = x_batch_f32[M, K] * w_f16^T[N, K]`.
    /// Requires `M` (`batch_size`), `N` (`n_rows`), and `K` (`n_cols`) to be positive multiples of 16.
    #[allow(clippy::too_many_arguments)]
    pub fn tensor_core_gemm_f16(
        &self,
        weight_f16_bytes: &[u8],
        n_rows: usize,
        n_cols: usize,
        x_batch_f32: &[f32],
        batch_size: usize,
        out_batch_f32: &mut [f32],
    ) -> Result<()> {
        if batch_size == 0 || n_rows == 0 || n_cols == 0 {
            return Ok(());
        }
        if batch_size % 16 != 0 || n_rows % 16 != 0 || n_cols % 16 != 0
        {
            return Err(ComputeError::InvalidConfig(
                "tensor_core_gemm_f16 requires batch_size, n_rows, n_cols to be multiples of 16",
            ));
        }
        if weight_f16_bytes.len() != n_rows * n_cols * 2
            || x_batch_f32.len() != batch_size * n_cols
            || out_batch_f32.len() != batch_size * n_rows
        {
            return Err(ComputeError::DimensionMismatch {
                context: "CudaAccelerator::tensor_core_gemm_f16",
                expected: batch_size * n_rows,
                actual: out_batch_f32.len(),
            });
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed for tensor_core_gemm_f16",
                ));
            }
            let x_f32_bytes = std::mem::size_of_val(x_batch_f32);
            let x_f16_bytes = batch_size * n_cols * 2;
            let y_bytes = std::mem::size_of_val(out_batch_f32);

            let mut d_x_f32: CUdeviceptr = 0;
            let mut d_x_f16: CUdeviceptr = 0;
            let mut d_y: CUdeviceptr = 0;
            if (self.fns.cu_mem_alloc)(&mut d_x_f32, x_f32_bytes) != CUDA_SUCCESS
                || (self.fns.cu_mem_alloc)(&mut d_x_f16, x_f16_bytes) != CUDA_SUCCESS
                || (self.fns.cu_mem_alloc)(&mut d_y, y_bytes) != CUDA_SUCCESS
            {
                if d_x_f32 != 0 {
                    let _ = (self.fns.cu_mem_free)(d_x_f32);
                }
                if d_x_f16 != 0 {
                    let _ = (self.fns.cu_mem_free)(d_x_f16);
                }
                if d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(d_y);
                }
                return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc failed for TC GEMM"));
            }

            let d_w = Self::upload_scratch_w(&self.fns, &mut ws, weight_f16_bytes)?;
            let rc_up = (self.fns.cu_memcpy_htod_async)(
                d_x_f32,
                x_batch_f32.as_ptr() as *const c_void,
                x_f32_bytes,
                ws.stream,
            );
            let n_x = (batch_size * n_cols) as u32;
            let mut arg_src = d_x_f32;
            let mut arg_dst = d_x_f16;
            let mut arg_nx = n_x;
            let mut cvt_params: [*mut c_void; 3] = [
                (&mut arg_src as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_dst as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_nx as *mut u32) as *mut c_void,
            ];
            let rc_cvt = if rc_up == CUDA_SUCCESS {
                (self.fns.cu_launch_kernel)(
                    self.fn_f32_to_f16,
                    n_x.div_ceil(256).max(1),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ws.stream,
                    cvt_params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            } else {
                rc_up
            };

            let mut arg_x = d_x_f16;
            let mut arg_w = d_w;
            let mut arg_y = d_y;
            let mut arg_m = batch_size as u32;
            let mut arg_n = n_rows as u32;
            let mut arg_k = n_cols as u32;
            let mut arg_ld_y = n_rows as u32;
            let mut gemm_params: [*mut c_void; 7] = [
                (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_m as *mut u32) as *mut c_void,
                (&mut arg_n as *mut u32) as *mut c_void,
                (&mut arg_k as *mut u32) as *mut c_void,
                (&mut arg_ld_y as *mut u32) as *mut c_void,
            ];
            let rc_gemm = if rc_cvt == CUDA_SUCCESS {
                if n_cols % 32 == 0 {
                    let smem_fn = if self.use_tc_fp16_acc && n_cols <= 4096 {
                        self.fn_tc_gemm_f16_acc_smem
                    } else {
                        self.fn_tc_gemm_f16_smem
                    };
                    (self.fns.cu_launch_kernel)(
                        smem_fn,
                        (n_rows as u32).div_ceil(128).max(1),
                        (batch_size as u32).div_ceil(64).max(1),
                        1,
                        256,
                        1,
                        1,
                        0,
                        ws.stream,
                        gemm_params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                } else {
                    (self.fns.cu_launch_kernel)(
                        self.fn_tc_gemm_f16,
                        (n_rows as u32).div_ceil(64).max(1),
                        (batch_size as u32).div_ceil(64).max(1),
                        1,
                        128,
                        1,
                        1,
                        0,
                        ws.stream,
                        gemm_params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                }
            } else {
                rc_cvt
            };

            let rc_dn = if rc_gemm == CUDA_SUCCESS {
                (self.fns.cu_memcpy_dtoh_async)(
                    out_batch_f32.as_mut_ptr() as *mut c_void,
                    d_y,
                    y_bytes,
                    ws.stream,
                )
            } else {
                rc_gemm
            };
            let rc_sync = if rc_dn == CUDA_SUCCESS {
                (self.fns.cu_stream_synchronize)(ws.stream)
            } else {
                rc_dn
            };

            let _ = (self.fns.cu_mem_free)(d_x_f32);
            let _ = (self.fns.cu_mem_free)(d_x_f16);
            let _ = (self.fns.cu_mem_free)(d_y);

            if rc_sync != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA Tensor Core WMMA GEMM execution failed",
                ));
            }
            Ok(())
        }
    }

    /// Executes `out = W * x` directly on the NVIDIA GPU in physical VRAM using PTX warp-shuffle kernels.
    ///
    /// Resident weight tensors are cached in physical VRAM across calls (`vram_cache`) so subsequent
    /// tokens incur zero PCIe weight upload overhead.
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

    /// Executes batched `out_batch[b, :] = W * x_batch[b, :]` on the NVIDIA GPU in physical VRAM
    /// with a single host-to-device batch transfer, queued async stream launches, and a single
    /// device-to-host transfer + stream synchronization.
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
        // Hardware Tensor Core WMMA acceleration (`wmma.mma.sync.aligned.m16n16k16`)
        // for F16 batched prefill whenever batch_size >= 16 and matrix dims are multiples of 16.
        if weight_type == GgmlType::F16
            && batch_size >= 16
            && n_rows >= 16
            && n_cols >= 16
            && n_rows % 16 == 0
            && n_cols % 16 == 0
        {
            let aligned_m = (batch_size / 16) * 16;
            if self
                .tensor_core_gemm_f16(
                    weight_bytes,
                    n_rows,
                    n_cols,
                    &x_batch[..aligned_m * n_cols],
                    aligned_m,
                    &mut out_batch[..aligned_m * n_rows],
                )
                .is_ok()
            {
                let rem = batch_size - aligned_m;
                if rem == 0 {
                    return Ok(());
                }
                let mut tail_tasks = [CudaMatmulTask {
                    weight_bytes,
                    weight_type,
                    n_rows,
                    out_batch: &mut out_batch[aligned_m * n_rows..],
                }];
                return self.matmul_group(
                    n_cols,
                    &x_batch[aligned_m * n_cols..],
                    rem,
                    &mut tail_tasks,
                );
            }
        }

        let mut tasks = [CudaMatmulTask {
            weight_bytes,
            weight_type,
            n_rows,
            out_batch,
        }];
        self.matmul_group(n_cols, x_batch, batch_size, &mut tasks)
    }

    /// Executes a group of matrix projections `tasks[i].out_batch = tasks[i].W * x_batch` sharing
    /// the same input vector/batch `x_batch` (`batch_size * n_cols`) in a single CUDA stream
    /// transaction (one `x_batch` upload and one stream synchronization across all tasks).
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
        let expected_x = batch_size.saturating_mul(n_cols);
        if x_batch.len() != expected_x {
            return Err(ComputeError::DimensionMismatch {
                context: "CudaAccelerator::matmul_group x_batch",
                expected: expected_x,
                actual: x_batch.len(),
            });
        }

        let use_padded_b8 = (2..8).contains(&batch_size)
            && tasks
                .iter()
                .any(|t| matches!(t.weight_type, GgmlType::Q4_K | GgmlType::Q6_K));
        let alloc_batch = if use_padded_b8 { 8 } else { batch_size };

        let mut total_y_bytes = 0usize;
        for t in tasks.iter() {
            let expected_y = batch_size.saturating_mul(t.n_rows);
            if t.out_batch.len() != expected_y {
                return Err(ComputeError::DimensionMismatch {
                    context: "CudaAccelerator::matmul_group out_batch",
                    expected: expected_y,
                    actual: t.out_batch.len(),
                });
            }
            let stride = row_byte_size(t.weight_type, n_cols)?;
            let expected_w = t.n_rows.saturating_mul(stride);
            if t.weight_bytes.len() != expected_w {
                return Err(ComputeError::InvalidBufferSize {
                    context: "CudaAccelerator::matmul_group weight_bytes",
                    expected: expected_w,
                    actual: t.weight_bytes.len(),
                });
            }
            if !self.supports_type(t.weight_type) {
                return Err(ComputeError::UnsupportedQuantType(t.weight_type));
            }
            let task_alloc_y = alloc_batch
                .saturating_mul(t.n_rows)
                .saturating_mul(std::mem::size_of::<f32>());
            total_y_bytes = total_y_bytes.saturating_add(task_alloc_y);
        }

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

            let x_bytes = std::mem::size_of_val(x_batch);
            let x_alloc_bytes = alloc_batch
                .saturating_mul(n_cols)
                .saturating_mul(std::mem::size_of::<f32>());
            let x_one_bytes = (n_cols * std::mem::size_of::<f32>()) as u64;

            if ws.x_cap < x_alloc_bytes {
                if ws.d_x != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_x);
                    ws.d_x = 0;
                    ws.x_cap = 0;
                }
                let alloc_len = x_alloc_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_x, alloc_len) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_x failed"));
                }
                ws.x_cap = alloc_len;
            }

            if ws.y_cap < total_y_bytes {
                if ws.d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_y);
                    ws.d_y = 0;
                    ws.y_cap = 0;
                }
                let alloc_len = total_y_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_y, alloc_len) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_y failed"));
                }
                ws.y_cap = alloc_len;
            }

            let tc_bufs = {
                let stream = ws.stream;
                let res = &mut ws.resident;
                self.prepare_tc_gemm_ctx(stream, res, batch_size, n_cols)
            };

            if (self.fns.cu_memcpy_htod_async)(
                ws.d_x,
                x_batch.as_ptr() as *const c_void,
                x_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuMemcpyHtoDAsync d_x failed"));
            }

            let d_x_q8_1 = if batch_size == 1
                && n_cols >= 1024
                && tasks.iter().any(|t| Self::supports_dp4a_cols(t.weight_type, n_cols))
                && tasks
                    .iter()
                    .map(|t| t.n_rows.saturating_mul(n_cols))
                    .sum::<usize>()
                    >= 262_144
            {
                let xq8_bytes = (n_cols / 32).saturating_mul(36);
                let stream = ws.stream;
                let d_x = ws.d_x;
                let res = &mut ws.resident;
                if Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_x_q8_1,
                    &mut res.x_q8_1_cap,
                    xq8_bytes,
                    4096,
                )
                .is_ok()
                {
                    let d_x_q8 = res.d_x_q8_1;
                    self.launch_quantize_q8_1(stream, d_x, d_x_q8, n_cols)?;
                    Some(d_x_q8)
                } else {
                    None
                }
            } else {
                None
            };

            let mut y_offset_bytes = 0u64;
            let mut tc_x_converted = false;
            for t in tasks.iter_mut() {
                let w_bytes = t.weight_bytes.len();
                let y_task_bytes = std::mem::size_of_val(t.out_batch);
                let y_alloc_bytes = alloc_batch
                    .saturating_mul(t.n_rows)
                    .saturating_mul(std::mem::size_of::<f32>());
                let cache_key = (w_bytes, weight_fingerprint_128(t.weight_bytes));

                let d_w = if let Some(cached_ptr) = Self::try_cache_or_promote_weight(
                    &self.fns,
                    &mut ws,
                    cache_key,
                    t.weight_bytes,
                    false,
                )? {
                    cached_ptr
                } else {
                    Self::upload_scratch_w(&self.fns, &mut ws, t.weight_bytes)?
                };

                let d_y_task = ws.d_y + y_offset_bytes;
                if use_padded_b8 && matches!(t.weight_type, GgmlType::Q4_K | GgmlType::Q6_K) {
                    let func_b8 = if t.weight_type == GgmlType::Q4_K {
                        self.fn_matmul_q4_k_b8
                    } else {
                        self.fn_matmul_q6_k_b8
                    };
                    let warps = self.dispatch_warps_per_cta();
                    let block_x = warps * 32;
                    let grid_x = (t.n_rows as u32).div_ceil(warps).max(1);
                    let mut arg_w: CUdeviceptr = d_w;
                    let mut arg_x: CUdeviceptr = ws.d_x;
                    let mut arg_y: CUdeviceptr = d_y_task;
                    let mut arg_rows: u32 = t.n_rows as u32;
                    let mut arg_cols: u32 = n_cols as u32;
                    let mut params: [*mut c_void; 5] = [
                        (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_rows as *mut u32) as *mut c_void,
                        (&mut arg_cols as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        func_b8,
                        grid_x,
                        1,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        ws.stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig(
                            "CUDA cuLaunchKernel padded matmul_b8 failed",
                        ));
                    }
                } else {
                    let used_tc = self.launch_device_matmul_ex(
                        ws.stream,
                        d_w,
                        t.weight_type,
                        ws.d_x,
                        d_y_task,
                        t.n_rows,
                        n_cols,
                        batch_size,
                        tc_bufs,
                        tc_x_converted,
                        d_x_q8_1,
                    )?;
                    if used_tc {
                        tc_x_converted = true;
                    }
                }

                if (self.fns.cu_memcpy_dtoh_async)(
                    t.out_batch.as_mut_ptr() as *mut c_void,
                    d_y_task,
                    y_task_bytes,
                    ws.stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemcpyDtoHAsync d_y failed"));
                }

                y_offset_bytes += y_alloc_bytes as u64;
            }

            let _ = x_one_bytes;
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);
        }

        Ok(())
    }

    /// Executes Online-Softmax FlashAttention (`cipanion_flash_attn_f32`) directly on the NVIDIA GPU
    /// using 2 KiB per-block shared SRAM and zero $N$-length VRAM score buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_f32(
        &self,
        q: &[f32],
        k_layer_bytes: &[u8],
        v_layer_bytes: &[u8],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_t: usize,
        attend_len: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.flash_attention_impl(
            self.fn_flash_attn_f32,
            4,
            q,
            k_layer_bytes,
            v_layer_bytes,
            n_heads,
            n_kv_heads,
            head_dim,
            start_t,
            attend_len,
            out,
        )
    }

    /// Executes FP16 Online-Softmax FlashAttention (`cipanion_flash_attn_f16`) directly on the NVIDIA GPU
    /// using native hardware `cvt.f32.f16` + 2 KiB per-block shared SRAM (default Balanced / HPC KV precision).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_f16(
        &self,
        q: &[f32],
        k_layer_bytes: &[u8],
        v_layer_bytes: &[u8],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_t: usize,
        attend_len: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.flash_attention_impl(
            self.fn_flash_attn_f16,
            2,
            q,
            k_layer_bytes,
            v_layer_bytes,
            n_heads,
            n_kv_heads,
            head_dim,
            start_t,
            attend_len,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_impl(
        &self,
        func: CUfunction,
        elem_bytes: usize,
        q: &[f32],
        k_layer_bytes: &[u8],
        v_layer_bytes: &[u8],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_t: usize,
        attend_len: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if head_dim == 0 || head_dim > 256 || n_heads == 0 || n_kv_heads == 0 || attend_len == 0 {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::flash_attention invalid dimensions",
            ));
        }
        let q_bytes = std::mem::size_of_val(q);
        let out_bytes = std::mem::size_of_val(out);
        let k_bytes = k_layer_bytes.len();
        let v_bytes = v_layer_bytes.len();
        let expected_kv = attend_len
            .saturating_mul(n_kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(elem_bytes);
        if q.len() != n_heads * head_dim
            || out.len() != n_heads * head_dim
            || k_bytes < expected_kv
            || v_bytes < expected_kv
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::flash_attention buffer size mismatch",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed for flash_attention_f32",
                ));
            }

            if ws.x_cap < q_bytes {
                if ws.d_x != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_x);
                    ws.d_x = 0;
                    ws.x_cap = 0;
                }
                let alloc = q_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_x, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_x failed"));
                }
                ws.x_cap = alloc;
            }
            if ws.y_cap < out_bytes {
                if ws.d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_y);
                    ws.d_y = 0;
                    ws.y_cap = 0;
                }
                let alloc = out_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_y, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_y failed"));
                }
                ws.y_cap = alloc;
            }
            if ws.kv_k_cap < expected_kv {
                if ws.d_kv_k != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_kv_k);
                    ws.d_kv_k = 0;
                    ws.kv_k_cap = 0;
                }
                let alloc = expected_kv.next_multiple_of(65_536);
                if (self.fns.cu_mem_alloc)(&mut ws.d_kv_k, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_kv_k failed"));
                }
                ws.kv_k_cap = alloc;
            }
            if ws.kv_v_cap < expected_kv {
                if ws.d_kv_v != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_kv_v);
                    ws.d_kv_v = 0;
                    ws.kv_v_cap = 0;
                }
                let alloc = expected_kv.next_multiple_of(65_536);
                if (self.fns.cu_mem_alloc)(&mut ws.d_kv_v, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_kv_v failed"));
                }
                ws.kv_v_cap = alloc;
            }

            if (self.fns.cu_memcpy_htod_async)(
                ws.d_x,
                q.as_ptr() as *const c_void,
                q_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_htod_async)(
                    ws.d_kv_k,
                    k_layer_bytes.as_ptr() as *const c_void,
                    expected_kv,
                    ws.stream,
                ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_htod_async)(
                    ws.d_kv_v,
                    v_layer_bytes.as_ptr() as *const c_void,
                    expected_kv,
                    ws.stream,
                ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyHtoDAsync failed for flash_attention_f32",
                ));
            }

            let mut arg_q: CUdeviceptr = ws.d_x;
            let mut arg_k: CUdeviceptr = ws.d_kv_k;
            let mut arg_v: CUdeviceptr = ws.d_kv_v;
            let mut arg_out: CUdeviceptr = ws.d_y;
            let mut arg_n_heads: u32 = n_heads as u32;
            let mut arg_n_kv_heads: u32 = n_kv_heads as u32;
            let mut arg_hd: u32 = head_dim as u32;
            let mut arg_start_t: u32 = start_t as u32;
            let mut arg_attend_len: u32 = attend_len as u32;
            let mut arg_scale: f32 = 1.0 / (head_dim as f32).sqrt();

            let mut params: [*mut c_void; 10] = [
                (&mut arg_q as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_k as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_v as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_out as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_n_heads as *mut u32) as *mut c_void,
                (&mut arg_n_kv_heads as *mut u32) as *mut c_void,
                (&mut arg_hd as *mut u32) as *mut c_void,
                (&mut arg_start_t as *mut u32) as *mut c_void,
                (&mut arg_attend_len as *mut u32) as *mut c_void,
                (&mut arg_scale as *mut f32) as *mut c_void,
            ];

            let rc = (self.fns.cu_launch_kernel)(
                func,
                n_heads as u32,
                1,
                1,
                32,
                1,
                1,
                0,
                ws.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel flash_attn_f32 failed",
                ));
            }

            if (self.fns.cu_memcpy_dtoh_async)(
                out.as_mut_ptr() as *mut c_void,
                ws.d_y,
                out_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyDtoHAsync failed for flash_attention_f32",
                ));
            }
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);
        }

        Ok(())
    }

    /// Executes the fused **Next-Gen FlashAttention-2 FP16 CUDA PTX kernel**
    /// (`cipanion_flash_attn_nextgen_f16`) supporting:
    /// - Arbitrary `k_head_dim != v_head_dim` up to 640 (DeepSeek V3/R1 Absorbed MLA `576/512`, Gemma 4 Global `512`)
    /// - Variable KV-cache strides (`kv_pos_stride_elems`, `kv_head_stride_elems`) with zero host repacking
    /// - Fused Gemma 2/4 logit soft-capping (`cap * tanh(score / cap)`)
    /// - Sliding-window attention (`start_t..attend_len`)
    /// - Optional OpenAI `gpt-oss` per-head learned attention sinks.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_nextgen_f16(
        &self,
        q: &[f32],
        k_layer_bytes: &[u8],
        v_layer_bytes: &[u8],
        n_heads: usize,
        n_kv_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        kv_pos_stride_elems: usize,
        kv_head_stride_elems: usize,
        start_t: usize,
        attend_len: usize,
        scale: f32,
        logit_softcap: Option<f32>,
        sinks: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        if k_head_dim == 0
            || v_head_dim == 0
            || k_head_dim > 640
            || v_head_dim > 640
            || n_heads == 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || attend_len == 0
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::flash_attention_nextgen_f16 invalid dimensions",
            ));
        }
        let q_bytes = std::mem::size_of_val(q);
        let sinks_bytes = sinks.map_or(0, std::mem::size_of_val);
        let x_total_bytes = q_bytes.saturating_add(sinks_bytes);
        let out_bytes = std::mem::size_of_val(out);
        let expected_kv = attend_len
            .saturating_mul(kv_pos_stride_elems)
            .saturating_mul(2);
        if q.len() != n_heads * k_head_dim
            || out.len() != n_heads * v_head_dim
            || k_layer_bytes.len() < expected_kv
            || v_layer_bytes.len() < expected_kv
            || sinks.is_some_and(|s| s.len() != n_heads)
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::flash_attention_nextgen_f16 buffer mismatch",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed for flash_attention_nextgen_f16",
                ));
            }
            if ws.x_cap < x_total_bytes {
                if ws.d_x != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_x);
                    ws.d_x = 0;
                    ws.x_cap = 0;
                }
                let alloc = x_total_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_x, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_x failed"));
                }
                ws.x_cap = alloc;
            }
            if ws.y_cap < out_bytes {
                if ws.d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_y);
                    ws.d_y = 0;
                    ws.y_cap = 0;
                }
                let alloc = out_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_y, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_y failed"));
                }
                ws.y_cap = alloc;
            }
            if ws.kv_k_cap < expected_kv {
                if ws.d_kv_k != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_kv_k);
                    ws.d_kv_k = 0;
                    ws.kv_k_cap = 0;
                }
                let alloc = expected_kv.next_multiple_of(65_536);
                if (self.fns.cu_mem_alloc)(&mut ws.d_kv_k, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_kv_k failed"));
                }
                ws.kv_k_cap = alloc;
            }
            if ws.kv_v_cap < expected_kv {
                if ws.d_kv_v != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_kv_v);
                    ws.d_kv_v = 0;
                    ws.kv_v_cap = 0;
                }
                let alloc = expected_kv.next_multiple_of(65_536);
                if (self.fns.cu_mem_alloc)(&mut ws.d_kv_v, alloc) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_kv_v failed"));
                }
                ws.kv_v_cap = alloc;
            }

            if (self.fns.cu_memcpy_htod_async)(
                ws.d_x,
                q.as_ptr() as *const c_void,
                q_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_htod_async)(
                    ws.d_kv_k,
                    k_layer_bytes.as_ptr() as *const c_void,
                    expected_kv,
                    ws.stream,
                ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_htod_async)(
                    ws.d_kv_v,
                    v_layer_bytes.as_ptr() as *const c_void,
                    expected_kv,
                    ws.stream,
                ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyHtoDAsync failed for flash_attention_nextgen_f16",
                ));
            }
            let mut arg_sinks: CUdeviceptr = 0;
            if let Some(sk) = sinks {
                let d_sinks = ws.d_x + q_bytes as u64;
                if (self.fns.cu_memcpy_htod_async)(
                    d_sinks,
                    sk.as_ptr() as *const c_void,
                    sinks_bytes,
                    ws.stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemcpyHtoDAsync sinks failed",
                    ));
                }
                arg_sinks = d_sinks;
            }

            let mut arg_q: CUdeviceptr = ws.d_x;
            let mut arg_k: CUdeviceptr = ws.d_kv_k;
            let mut arg_v: CUdeviceptr = ws.d_kv_v;
            let mut arg_out: CUdeviceptr = ws.d_y;
            let mut arg_n_heads: u32 = n_heads as u32;
            let mut arg_n_kv_heads: u32 = n_kv_heads as u32;
            let mut arg_k_hd: u32 = k_head_dim as u32;
            let mut arg_v_hd: u32 = v_head_dim as u32;
            let mut arg_pos_stride: u32 = kv_pos_stride_elems as u32;
            let mut arg_head_stride: u32 = kv_head_stride_elems as u32;
            let mut arg_start_t: u32 = start_t as u32;
            let mut arg_attend_len: u32 = attend_len as u32;
            let mut arg_scale: f32 = scale;
            let mut arg_softcap: f32 = logit_softcap.unwrap_or(0.0);

            let mut params: [*mut c_void; 15] = [
                (&mut arg_q as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_k as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_v as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_out as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_sinks as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_n_heads as *mut u32) as *mut c_void,
                (&mut arg_n_kv_heads as *mut u32) as *mut c_void,
                (&mut arg_k_hd as *mut u32) as *mut c_void,
                (&mut arg_v_hd as *mut u32) as *mut c_void,
                (&mut arg_pos_stride as *mut u32) as *mut c_void,
                (&mut arg_head_stride as *mut u32) as *mut c_void,
                (&mut arg_start_t as *mut u32) as *mut c_void,
                (&mut arg_attend_len as *mut u32) as *mut c_void,
                (&mut arg_scale as *mut f32) as *mut c_void,
                (&mut arg_softcap as *mut f32) as *mut c_void,
            ];

            let rc = (self.fns.cu_launch_kernel)(
                self.fn_flash_attn_nextgen_f16,
                n_heads as u32,
                1,
                1,
                32,
                1,
                1,
                0,
                ws.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel flash_attn_nextgen_f16 failed",
                ));
            }
            if (self.fns.cu_memcpy_dtoh_async)(
                out.as_mut_ptr() as *mut c_void,
                ws.d_y,
                out_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyDtoHAsync failed for flash_attention_nextgen_f16",
                ));
            }
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);
        }

        Ok(())
    }

    /// Allocates GPU-resident FP16 KV-cache buffers in physical VRAM for all `n_layers` layers
    /// and re-balances `vram_cache_budget` from the remaining live free VRAM so weights and KV-cache
    /// co-exist without spilling into slow WDDM shared system RAM.
    ///
    /// Returns `true` if GPU-resident KV-cache was successfully allocated, or `false` if VRAM is
    /// insufficient (in which case callers fall back seamlessly to the hybrid CPU/GPU path).
    pub fn init_gpu_resident_kv(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> bool {
        self.init_gpu_resident_kv_masked(n_layers, n_kv_heads, head_dim, max_seq_len, None)
    }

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

    pub fn init_gpu_resident_kv_masked_ex(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        kv_layer_mask: Option<&[bool]>,
        force_f16_kv: bool,
    ) -> bool {
        let mode = if head_dim % 32 == 0 && !force_f16_kv {
            GpuKvMode::Q8_0
        } else {
            GpuKvMode::F16
        };
        self.init_gpu_resident_kv_with_mode(
            n_layers,
            n_kv_heads,
            head_dim,
            max_seq_len,
            kv_layer_mask,
            mode,
        )
    }

    /// Allocates GPU-resident KV-cache in VRAM using explicit [`GpuKvMode`] (`F16`, `Q8_0`, `Q4_0`, `TurboQuant`).
    pub fn init_gpu_resident_kv_with_mode(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        kv_layer_mask: Option<&[bool]>,
        requested_mode: GpuKvMode,
    ) -> bool {
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 256 || max_seq_len == 0 {
            return false;
        }
        if let Some(mask) = kv_layer_mask
            && mask.len() != n_layers
        {
            return false;
        }
        let mode = match requested_mode {
            GpuKvMode::F16 => GpuKvMode::F16,
            GpuKvMode::Q8_0 => {
                if head_dim % 32 == 0 { GpuKvMode::Q8_0 } else { GpuKvMode::F16 }
            }
            GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                if head_dim % 32 == 0 && head_dim <= 128 {
                    requested_mode
                } else if head_dim % 32 == 0 {
                    GpuKvMode::Q8_0
                } else {
                    GpuKvMode::F16
                }
            }
        };
        let active_kv_layers = match kv_layer_mask {
            Some(mask) => mask.iter().filter(|&&enabled| enabled).count().max(1),
            None => n_layers,
        };
        let kv_dim = n_kv_heads.saturating_mul(head_dim);
        let use_scales = mode.is_quantized();
        let Some(layer_kv_bytes) = max_seq_len.checked_mul(mode.data_bytes_per_pos(kv_dim)) else {
            return false;
        };
        let layer_scale_bytes = if use_scales {
            let Some(sb) = max_seq_len.checked_mul(mode.scale_bytes_per_pos(kv_dim)) else {
                return false;
            };
            sb
        } else {
            0
        };
        let Some(total_kv_bytes) = layer_kv_bytes
            .checked_add(layer_scale_bytes)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(active_kv_layers))
        else {
            return false;
        };

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return false;
            }
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);

            {
                Self::destroy_all_graphs(&self.fns, &mut ws.resident);
                ws.resident.full_graph_disabled = false;
                let res = &mut ws.resident;
                for ptr in res
                    .kv_k_layers
                    .drain(..)
                    .chain(res.kv_v_layers.drain(..))
                    .chain(res.kv_k_scales.drain(..))
                    .chain(res.kv_v_scales.drain(..))
                {
                    if ptr != 0 {
                        let _ = (self.fns.cu_mem_free)(ptr);
                    }
                }
            }
            ws.resident.kv_mode = GpuKvMode::F16;
            ws.resident.kv_n_layers = 0;
            ws.resident.kv_n_kv_heads = 0;
            ws.resident.kv_head_dim = 0;
            ws.resident.kv_max_seq_len = 0;

            let mut free_mem = 0usize;
            let mut live_total = self.vram_total_bytes as usize;
            let avail_free = if let Some(get_info) = self.fns.cu_mem_get_info
                && get_info(&mut free_mem, &mut live_total) == CUDA_SUCCESS
                && free_mem > 0
            {
                free_mem
            } else {
                ((self.vram_total_bytes as f64) * 0.72) as usize
            };
            let reserve = compute_adaptive_vram_reserve(
                avail_free,
                live_total,
                ws.vram_cache_bytes,
                cfg!(target_os = "windows"),
            );
            if total_kv_bytes.saturating_add(reserve) > avail_free {
                return false;
            }

            let mut k_layers = Vec::with_capacity(n_layers);
            let mut v_layers = Vec::with_capacity(n_layers);
            let mut k_scales = Vec::with_capacity(if use_scales { n_layers } else { 0 });
            let mut v_scales = Vec::with_capacity(if use_scales { n_layers } else { 0 });
            let mut alloc_ok = true;
            for l in 0..n_layers {
                if kv_layer_mask.is_some_and(|mask| !mask[l]) {
                    k_layers.push(0);
                    v_layers.push(0);
                    if use_scales {
                        k_scales.push(0);
                        v_scales.push(0);
                    }
                    continue;
                }
                let mut dk: CUdeviceptr = 0;
                let mut dv: CUdeviceptr = 0;
                let mut dks: CUdeviceptr = 0;
                let mut dvs: CUdeviceptr = 0;
                let ok_data = (self.fns.cu_mem_alloc)(&mut dk, layer_kv_bytes) == CUDA_SUCCESS
                    && (self.fns.cu_mem_alloc)(&mut dv, layer_kv_bytes) == CUDA_SUCCESS;
                let ok_scales = !use_scales
                    || ((self.fns.cu_mem_alloc)(&mut dks, layer_scale_bytes) == CUDA_SUCCESS
                        && (self.fns.cu_mem_alloc)(&mut dvs, layer_scale_bytes) == CUDA_SUCCESS);
                if !ok_data || !ok_scales {
                    for p in [dk, dv, dks, dvs] {
                        if p != 0 {
                            let _ = (self.fns.cu_mem_free)(p);
                        }
                    }
                    alloc_ok = false;
                    break;
                }
                k_layers.push(dk);
                v_layers.push(dv);
                if use_scales {
                    k_scales.push(dks);
                    v_scales.push(dvs);
                }
            }

            if !alloc_ok {
                for ptr in k_layers
                    .into_iter()
                    .chain(v_layers)
                    .chain(k_scales)
                    .chain(v_scales)
                {
                    if ptr != 0 {
                        let _ = (self.fns.cu_mem_free)(ptr);
                    }
                }
                return false;
            }

            ws.resident.kv_k_layers = k_layers;
            ws.resident.kv_v_layers = v_layers;
            ws.resident.kv_k_scales = k_scales;
            ws.resident.kv_v_scales = v_scales;
            ws.resident.kv_mode = mode;
            ws.resident.kv_n_layers = n_layers;
            ws.resident.kv_n_kv_heads = n_kv_heads;
            ws.resident.kv_head_dim = head_dim;
            ws.resident.kv_max_seq_len = max_seq_len;

            let mut free_after = 0usize;
            if let Some(get_info) = self.fns.cu_mem_get_info
                && get_info(&mut free_after, &mut live_total) == CUDA_SUCCESS
                && free_after > 0
            {
                let post_reserve = compute_adaptive_vram_reserve(
                    free_after,
                    live_total,
                    ws.vram_cache_bytes.saturating_add(total_kv_bytes),
                    cfg!(target_os = "windows"),
                );
                let add_budget = free_after.saturating_sub(post_reserve);
                ws.vram_cache_budget = ws.vram_cache_bytes.saturating_add(add_budget);
            } else {
                ws.vram_cache_budget = ws.vram_cache_budget.saturating_sub(total_kv_bytes);
            }
        }

        true
    }

    /// Returns `true` if GPU-resident FP16 KV-cache is active for single-stream layer execution.
    pub fn has_gpu_resident_kv(&self) -> bool {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ws.resident.kv_n_layers > 0
            && ws.resident.kv_k_layers.len() == ws.resident.kv_n_layers
            && ws.resident.kv_v_layers.len() == ws.resident.kv_n_layers
    }

    /// Maximum total KV-cache positions allocated in VRAM for GPU-resident execution.
    pub fn gpu_resident_kv_max_seq_len(&self) -> usize {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ws.resident.kv_max_seq_len
    }

    /// Returns the active GPU-resident KV-cache storage mode (`F16`, `Q8_0`, `Q4_0`, or `TurboQuant`).
    pub fn gpu_resident_kv_mode(&self) -> GpuKvMode {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ws.resident.kv_mode
    }

    /// Total bytes allocated in VRAM for the GPU-resident KV-cache.
    pub fn gpu_resident_kv_bytes(&self) -> usize {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let active_layers = ws.resident.kv_k_layers.iter().filter(|&&p| p != 0).count();
        let kv_dim = ws.resident.kv_n_kv_heads.saturating_mul(ws.resident.kv_head_dim);
        let per_pos = ws
            .resident
            .kv_mode
            .data_bytes_per_pos(kv_dim)
            .saturating_add(ws.resident.kv_mode.scale_bytes_per_pos(kv_dim));
        active_layers
            .saturating_mul(2)
            .saturating_mul(ws.resident.kv_max_seq_len)
            .saturating_mul(per_pos)
    }

    /// Returns `true` if `weight_bytes` is already cached in VRAM or fits within remaining VRAM cache budget.
    pub fn can_keep_weight_in_vram(&self, weight_bytes: &[u8]) -> bool {
        let w_bytes = weight_bytes.len();
        let cache_key = (w_bytes, weight_fingerprint_128(weight_bytes));
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ws.vram_cache.contains_key(&cache_key)
            || ws.vram_cache_bytes.saturating_add(w_bytes) <= ws.vram_cache_budget
    }

    /// Returns `(graph_captures, graph_launches)` telemetry for CUDA Graph accelerated decode.
    pub fn cuda_graph_stats(&self) -> (u64, u64) {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (ws.resident.graph_captures, ws.resident.graph_launches)
    }

    /// Returns and resets accumulated per-stage GPU profile timings (when `CIPANION_PROFILE_GPU=1`).
    pub fn take_gpu_profile(&self) -> GpuProfileBreakdown {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut ws.resident.profile)
    }

    /// Downloads `0..seq_len` from GPU-resident FP16 KV-cache layers into host [`crate::KvCache`]
    /// so persistent `.ckv` NVMe snapshots work seamlessly even when GPU-resident mode is active.
    pub fn gpu_sync_kv_to_host(&self, kv_cache: &mut crate::KvCache, seq_len: usize) -> Result<()> {
        if seq_len == 0 {
            kv_cache.clear();
            return Ok(());
        }
        let cfg = kv_cache.config();
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let res = &ws.resident;
        if res.kv_n_layers != cfg.n_layers
            || res.kv_n_kv_heads != cfg.n_kv_heads
            || res.kv_head_dim != cfg.head_dim
            || seq_len > res.kv_max_seq_len
        {
            return Err(ComputeError::InvalidConfig(
                "GPU-resident KV geometry mismatch during gpu_sync_kv_to_host",
            ));
        }
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let kv_mode = res.kv_mode;
        let has_scales = kv_mode.is_quantized();
        let layer_data_bytes = seq_len * kv_mode.data_bytes_per_pos(kv_dim);
        let layer_scale_bytes = seq_len * kv_mode.scale_bytes_per_pos(kv_dim);
        let mut raw_k = vec![0u8; layer_data_bytes];
        let mut raw_v = vec![0u8; layer_data_bytes];
        let mut raw_ks = vec![0u8; layer_scale_bytes];
        let mut raw_vs = vec![0u8; layer_scale_bytes];
        let mut kf = vec![0.0f32; kv_dim];
        let mut vf = vec![0.0f32; kv_dim];
        kv_cache.clear();
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_sync_kv_to_host",
                ));
            }
            for l in 0..cfg.n_layers {
                if res.kv_k_layers[l] == 0 || res.kv_v_layers[l] == 0 {
                    continue;
                }
                let mut ok = (self.fns.cu_memcpy_dtoh_async)(
                    raw_k.as_mut_ptr() as *mut c_void,
                    res.kv_k_layers[l],
                    layer_data_bytes,
                    ws.stream,
                ) == CUDA_SUCCESS
                    && (self.fns.cu_memcpy_dtoh_async)(
                        raw_v.as_mut_ptr() as *mut c_void,
                        res.kv_v_layers[l],
                        layer_data_bytes,
                        ws.stream,
                    ) == CUDA_SUCCESS;
                if ok && has_scales {
                    ok = (self.fns.cu_memcpy_dtoh_async)(
                        raw_ks.as_mut_ptr() as *mut c_void,
                        res.kv_k_scales[l],
                        layer_scale_bytes,
                        ws.stream,
                    ) == CUDA_SUCCESS
                        && (self.fns.cu_memcpy_dtoh_async)(
                            raw_vs.as_mut_ptr() as *mut c_void,
                            res.kv_v_scales[l],
                            layer_scale_bytes,
                            ws.stream,
                        ) == CUDA_SUCCESS;
                }
                if !ok || (self.fns.cu_stream_synchronize)(ws.stream) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA DtoH KV sync failed in gpu_sync_kv_to_host",
                    ));
                }
                for pos in 0..seq_len {
                    match kv_mode {
                        GpuKvMode::Q8_0 => {
                            let base_q = pos * kv_dim;
                            let base_s = pos * (kv_dim / 32) * 2;
                            for b in 0..(kv_dim / 32) {
                                let sk = crate::float16::f16_to_f32(u16::from_le_bytes([
                                    raw_ks[base_s + b * 2],
                                    raw_ks[base_s + b * 2 + 1],
                                ]));
                                let sv = crate::float16::f16_to_f32(u16::from_le_bytes([
                                    raw_vs[base_s + b * 2],
                                    raw_vs[base_s + b * 2 + 1],
                                ]));
                                for j in 0..32 {
                                    let i = b * 32 + j;
                                    kf[i] = (raw_k[base_q + i] as i8) as f32 * sk;
                                    vf[i] = (raw_v[base_q + i] as i8) as f32 * sv;
                                }
                            }
                        }
                        GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                            let base_q = pos * (kv_dim / 2);
                            let base_s = pos * (kv_dim / 32) * 2;
                            for b in 0..(kv_dim / 32) {
                                let sk = crate::float16::f16_to_f32(u16::from_le_bytes([
                                    raw_ks[base_s + b * 2],
                                    raw_ks[base_s + b * 2 + 1],
                                ]));
                                let sv = crate::float16::f16_to_f32(u16::from_le_bytes([
                                    raw_vs[base_s + b * 2],
                                    raw_vs[base_s + b * 2 + 1],
                                ]));
                                for p in 0..16 {
                                    let bk = raw_k[base_q + b * 16 + p];
                                    let bv = raw_v[base_q + b * 16 + p];
                                    let i = b * 32 + p * 2;
                                    kf[i] = ((bk & 0x0f) as i32 - 8) as f32 * sk;
                                    kf[i + 1] = (((bk >> 4) & 0x0f) as i32 - 8) as f32 * sk;
                                    vf[i] = ((bv & 0x0f) as i32 - 8) as f32 * sv;
                                    vf[i + 1] = (((bv >> 4) & 0x0f) as i32 - 8) as f32 * sv;
                                }
                            }
                            if kv_mode == GpuKvMode::TurboQuant {
                                crate::kv_cache::fwht_blocks_inplace(&mut kf);
                                crate::kv_cache::fwht_blocks_inplace(&mut vf);
                            }
                        }
                        GpuKvMode::F16 => {
                            let base = pos * kv_dim * 2;
                            for i in 0..kv_dim {
                                let kb = u16::from_le_bytes([
                                    raw_k[base + i * 2],
                                    raw_k[base + i * 2 + 1],
                                ]);
                                let vb = u16::from_le_bytes([
                                    raw_v[base + i * 2],
                                    raw_v[base + i * 2 + 1],
                                ]);
                                kf[i] = crate::float16::f16_to_f32(kb);
                                vf[i] = crate::float16::f16_to_f32(vb);
                            }
                        }
                    }
                    kv_cache.append(l, pos, &kf, &vf)?;
                }
            }
        }
        Ok(())
    }

    /// Uploads a restored host [`crate::KvCache`] (`0..seq_len`) back into GPU-resident VRAM
    /// (`F16`, `Q8_0`, `Q4_0`, or `TurboQuant`) after loading a `.ckv` snapshot from NVMe SSD.
    pub fn gpu_sync_kv_from_host(&self, kv_cache: &crate::KvCache) -> Result<()> {
        let seq_len = kv_cache.seq_len();
        if seq_len == 0 {
            return Ok(());
        }
        let cfg = kv_cache.config();
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let res = &ws.resident;
        if res.kv_n_layers != cfg.n_layers
            || res.kv_n_kv_heads != cfg.n_kv_heads
            || res.kv_head_dim != cfg.head_dim
            || seq_len > res.kv_max_seq_len
        {
            return Err(ComputeError::InvalidConfig(
                "GPU-resident KV geometry mismatch during gpu_sync_kv_from_host",
            ));
        }
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let kv_mode = res.kv_mode;
        let has_scales = kv_mode.is_quantized();
        let layer_data_bytes = seq_len * kv_mode.data_bytes_per_pos(kv_dim);
        let layer_scale_bytes = seq_len * kv_mode.scale_bytes_per_pos(kv_dim);
        let mut raw_k = vec![0u8; layer_data_bytes];
        let mut raw_v = vec![0u8; layer_data_bytes];
        let mut raw_ks = vec![0u8; layer_scale_bytes];
        let mut raw_vs = vec![0u8; layer_scale_bytes];
        let mut kf = vec![0.0f32; kv_dim];
        let mut vf = vec![0.0f32; kv_dim];
        let ty = cfg.precision.ggml_type();
        let pos_stride = row_byte_size(ty, cfg.head_dim)? * cfg.n_kv_heads;
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_sync_kv_from_host",
                ));
            }
            for l in 0..cfg.n_layers {
                if res.kv_k_layers[l] == 0 || res.kv_v_layers[l] == 0 {
                    continue;
                }
                let k_slab = kv_cache
                    .layer_k_bytes(l, seq_len)
                    .ok_or(ComputeError::InvalidConfig("missing host K slab"))?;
                let v_slab = kv_cache
                    .layer_v_bytes(l, seq_len)
                    .ok_or(ComputeError::InvalidConfig("missing host V slab"))?;
                for pos in 0..seq_len {
                    let row_k = &k_slab[pos * pos_stride..(pos + 1) * pos_stride];
                    let row_v = &v_slab[pos * pos_stride..(pos + 1) * pos_stride];
                    dequantize_row(row_k, ty, &mut kf)?;
                    dequantize_row(row_v, ty, &mut vf)?;
                    if cfg.precision == crate::kv_cache::KvCachePrecision::TurboQuant {
                        crate::kv_cache::fwht_blocks_inplace(&mut kf);
                        crate::kv_cache::fwht_blocks_inplace(&mut vf);
                    }
                    match kv_mode {
                        GpuKvMode::Q8_0 => {
                            let dst_q = pos * kv_dim;
                            let dst_s = pos * (kv_dim / 32) * 2;
                            for b in 0..(kv_dim / 32) {
                                let mut amax_k = 0.0f32;
                                let mut amax_v = 0.0f32;
                                for j in 0..32 {
                                    amax_k = amax_k.max(kf[b * 32 + j].abs());
                                    amax_v = amax_v.max(vf[b * 32 + j].abs());
                                }
                                let sk = amax_k / 127.0;
                                let sv = amax_v / 127.0;
                                let inv_sk = if amax_k > 0.0 { 127.0 / amax_k } else { 0.0 };
                                let inv_sv = if amax_v > 0.0 { 127.0 / amax_v } else { 0.0 };
                                let sk_b = crate::float16::f32_to_f16(sk).to_le_bytes();
                                let sv_b = crate::float16::f32_to_f16(sv).to_le_bytes();
                                raw_ks[dst_s + b * 2] = sk_b[0];
                                raw_ks[dst_s + b * 2 + 1] = sk_b[1];
                                raw_vs[dst_s + b * 2] = sv_b[0];
                                raw_vs[dst_s + b * 2 + 1] = sv_b[1];
                                for j in 0..32 {
                                    let i = b * 32 + j;
                                    raw_k[dst_q + i] =
                                        (kf[i] * inv_sk).round().clamp(-127.0, 127.0) as i8 as u8;
                                    raw_v[dst_q + i] =
                                        (vf[i] * inv_sv).round().clamp(-127.0, 127.0) as i8 as u8;
                                }
                            }
                        }
                        GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                            if kv_mode == GpuKvMode::TurboQuant {
                                crate::kv_cache::fwht_blocks_inplace(&mut kf);
                                crate::kv_cache::fwht_blocks_inplace(&mut vf);
                            }
                            let dst_q = pos * (kv_dim / 2);
                            let dst_s = pos * (kv_dim / 32) * 2;
                            for b in 0..(kv_dim / 32) {
                                let mut amax_k = 0.0f32;
                                let mut amax_v = 0.0f32;
                                for j in 0..32 {
                                    amax_k = amax_k.max(kf[b * 32 + j].abs());
                                    amax_v = amax_v.max(vf[b * 32 + j].abs());
                                }
                                let sk = amax_k / 7.0;
                                let sv = amax_v / 7.0;
                                let inv_sk = if amax_k > 0.0 { 7.0 / amax_k } else { 0.0 };
                                let inv_sv = if amax_v > 0.0 { 7.0 / amax_v } else { 0.0 };
                                let sk_b = crate::float16::f32_to_f16(sk).to_le_bytes();
                                let sv_b = crate::float16::f32_to_f16(sv).to_le_bytes();
                                raw_ks[dst_s + b * 2] = sk_b[0];
                                raw_ks[dst_s + b * 2 + 1] = sk_b[1];
                                raw_vs[dst_s + b * 2] = sv_b[0];
                                raw_vs[dst_s + b * 2 + 1] = sv_b[1];
                                for p in 0..16 {
                                    let i = b * 32 + p * 2;
                                    let qk0 = ((kf[i] * inv_sk).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                                    let qk1 = ((kf[i + 1] * inv_sk).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                                    let qv0 = ((vf[i] * inv_sv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                                    let qv1 = ((vf[i + 1] * inv_sv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                                    raw_k[dst_q + b * 16 + p] = (qk0 & 0x0f) | ((qk1 & 0x0f) << 4);
                                    raw_v[dst_q + b * 16 + p] = (qv0 & 0x0f) | ((qv1 & 0x0f) << 4);
                                }
                            }
                        }
                        GpuKvMode::F16 => {
                            let dst_base = pos * kv_dim * 2;
                            for i in 0..kv_dim {
                                let kb = crate::float16::f32_to_f16(kf[i]).to_le_bytes();
                                let vb = crate::float16::f32_to_f16(vf[i]).to_le_bytes();
                                raw_k[dst_base + i * 2] = kb[0];
                                raw_k[dst_base + i * 2 + 1] = kb[1];
                                raw_v[dst_base + i * 2] = vb[0];
                                raw_v[dst_base + i * 2 + 1] = vb[1];
                            }
                        }
                    }
                }
                let mut ok = (self.fns.cu_memcpy_htod_async)(
                    res.kv_k_layers[l],
                    raw_k.as_ptr() as *const c_void,
                    layer_data_bytes,
                    ws.stream,
                ) == CUDA_SUCCESS
                    && (self.fns.cu_memcpy_htod_async)(
                        res.kv_v_layers[l],
                        raw_v.as_ptr() as *const c_void,
                        layer_data_bytes,
                        ws.stream,
                    ) == CUDA_SUCCESS;
                if ok && has_scales {
                    ok = (self.fns.cu_memcpy_htod_async)(
                        res.kv_k_scales[l],
                        raw_ks.as_ptr() as *const c_void,
                        layer_scale_bytes,
                        ws.stream,
                    ) == CUDA_SUCCESS
                        && (self.fns.cu_memcpy_htod_async)(
                            res.kv_v_scales[l],
                            raw_vs.as_ptr() as *const c_void,
                            layer_scale_bytes,
                            ws.stream,
                        ) == CUDA_SUCCESS;
                }
                if !ok {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA HtoD KV sync failed in gpu_sync_kv_from_host",
                    ));
                }
            }
            if (self.fns.cu_stream_synchronize)(ws.stream) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA stream sync failed in gpu_sync_kv_from_host",
                ));
            }
        }
        Ok(())
    }

    /// Explicitly invalidates any captured full-model decode CUDA Graph (e.g. when LoRA changes).
    pub fn gpu_invalidate_decode_graph(&self) {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            let _ = (self.fns.cu_ctx_set_current)(self.context);
            let _ = (self.fns.cu_stream_synchronize)(ws.stream);
            Self::destroy_full_decode_graph(&self.fns, &mut ws.resident);
        }
    }

    /// Attempts to execute the entire Transformer forward pass (all dense layers + final RMSNorm +
    /// LM head) for a single decode token at sequence position `pos` via **one** captured CUDA Graph
    /// (`cuGraphLaunch`), eliminating ~300+ per-token host kernel submissions and Rust dispatch work.
    ///
    /// Returns `Ok(true)` if the captured graph executed and wrote `hidden_in_out` & `logits_out`,
    /// or `Ok(false)` if no valid graph is captured yet.
    pub fn gpu_try_replay_decode_graph(
        &self,
        hidden_in_out: &mut [f32],
        pos: usize,
        logits_out: &mut [f32],
    ) -> Result<bool> {
        if gpu_profile_enabled() {
            return Ok(false);
        }
        let Some(graph_launch) = self.fns.cu_graph_launch else {
            return Ok(false);
        };
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(graph) = ws.resident.full_decode_graph else {
            return Ok(false);
        };
        if pos >= ws.resident.kv_max_seq_len
            || hidden_in_out.len() != graph.hidden_dim
            || logits_out.len() != graph.vocab_size
            || graph.ptr_sig != Self::resident_ptr_sig(&ws.resident)
            || ws.resident.d_pos == 0
        {
            return Ok(false);
        }
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_try_replay_decode_graph",
                ));
            }
            let stream = ws.stream;
            let d_hidden = ws.resident.d_hidden;
            let d_logits = ws.resident.d_logits;
            let d_pos = ws.resident.d_pos;
            let hidden_src = if !ws.resident.h_pinned_hidden.is_null()
                && ws.resident.h_pinned_hidden_cap >= hidden_in_out.len()
            {
                std::ptr::copy_nonoverlapping(
                    hidden_in_out.as_ptr(),
                    ws.resident.h_pinned_hidden,
                    hidden_in_out.len(),
                );
                ws.resident.h_pinned_hidden as *const c_void
            } else {
                hidden_in_out.as_ptr() as *const c_void
            };
            let pos_src = if !ws.resident.h_pinned_pos.is_null() {
                *ws.resident.h_pinned_pos = pos as u32;
                ws.resident.h_pinned_pos as *const c_void
            } else {
                ws.resident.h_pos_staging = pos as u32;
                (&ws.resident.h_pos_staging as *const u32) as *const c_void
            };
            if (self.fns.cu_memcpy_htod_async)(
                d_hidden,
                hidden_src,
                std::mem::size_of_val(hidden_in_out),
                stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA HtoD d_hidden failed in gpu_try_replay_decode_graph",
                ));
            }
            if (self.fns.cu_memcpy_htod_async)(
                d_pos,
                pos_src,
                std::mem::size_of::<u32>(),
                stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA HtoD d_pos failed in gpu_try_replay_decode_graph",
                ));
            }
            if graph_launch(graph.exec, stream) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuGraphLaunch failed in gpu_try_replay_decode_graph",
                ));
            }
            if (self.fns.cu_memcpy_dtoh_async)(
                hidden_in_out.as_mut_ptr() as *mut c_void,
                d_hidden,
                std::mem::size_of_val(hidden_in_out),
                stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH d_hidden failed in gpu_try_replay_decode_graph",
                ));
            }
            if (self.fns.cu_memcpy_dtoh_async)(
                logits_out.as_mut_ptr() as *mut c_void,
                d_logits,
                std::mem::size_of_val(logits_out),
                stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH d_logits failed in gpu_try_replay_decode_graph",
                ));
            }
            if (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuStreamSynchronize failed in gpu_try_replay_decode_graph",
                ));
            }
            ws.resident.graph_launches = ws.resident.graph_launches.saturating_add(1);
        }
        Ok(true)
    }

    /// Replays a captured full-model decode CUDA Graph for greedy decoding and downloads ONLY the
    /// 4-byte winning token ID computed on-GPU (`d_argmax_tok`), skipping 600KB+ logits PCIe DMA.
    pub fn gpu_try_replay_decode_graph_argmax(
        &self,
        hidden_in: &[f32],
        pos: usize,
    ) -> Result<Option<u32>> {
        if gpu_profile_enabled() {
            return Ok(None);
        }
        let Some(graph_launch) = self.fns.cu_graph_launch else {
            return Ok(None);
        };
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(graph) = ws.resident.full_decode_graph else {
            return Ok(None);
        };
        if pos >= ws.resident.kv_max_seq_len
            || hidden_in.len() != graph.hidden_dim
            || graph.ptr_sig != Self::resident_ptr_sig(&ws.resident)
            || ws.resident.d_pos == 0
            || ws.resident.d_argmax_tok == 0
        {
            return Ok(None);
        }
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_try_replay_decode_graph_argmax",
                ));
            }
            let stream = ws.stream;
            let d_hidden = ws.resident.d_hidden;
            let d_pos = ws.resident.d_pos;
            let d_argmax_tok = ws.resident.d_argmax_tok;
            let hidden_src = if !ws.resident.h_pinned_hidden.is_null()
                && ws.resident.h_pinned_hidden_cap >= hidden_in.len()
            {
                std::ptr::copy_nonoverlapping(
                    hidden_in.as_ptr(),
                    ws.resident.h_pinned_hidden,
                    hidden_in.len(),
                );
                ws.resident.h_pinned_hidden as *const c_void
            } else {
                hidden_in.as_ptr() as *const c_void
            };
            let pos_src = if !ws.resident.h_pinned_pos.is_null() {
                *ws.resident.h_pinned_pos = pos as u32;
                ws.resident.h_pinned_pos as *const c_void
            } else {
                ws.resident.h_pos_staging = pos as u32;
                (&ws.resident.h_pos_staging as *const u32) as *const c_void
            };
            if (self.fns.cu_memcpy_htod_async)(
                d_hidden,
                hidden_src,
                std::mem::size_of_val(hidden_in),
                stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_htod_async)(
                    d_pos,
                    pos_src,
                    std::mem::size_of::<u32>(),
                    stream,
                ) != CUDA_SUCCESS
                || graph_launch(graph.exec, stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA graph launch failed in gpu_try_replay_decode_graph_argmax",
                ));
            }
            let mut local_tok = 0u32;
            let tok_dst = if !ws.resident.h_pinned_argmax.is_null() {
                ws.resident.h_pinned_argmax as *mut c_void
            } else {
                (&mut local_tok as *mut u32) as *mut c_void
            };
            if (self.fns.cu_memcpy_dtoh_async)(
                tok_dst,
                d_argmax_tok,
                std::mem::size_of::<u32>(),
                stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH/sync failed in gpu_try_replay_decode_graph_argmax",
                ));
            }
            let tok = if !ws.resident.h_pinned_argmax.is_null() {
                *ws.resident.h_pinned_argmax
            } else {
                local_tok
            };
            ws.resident.graph_launches = ws.resident.graph_launches.saturating_add(1);
            ws.resident.argmax_graph_launches =
                ws.resident.argmax_graph_launches.saturating_add(1);
            Ok(Some(tok.min(graph.vocab_size.saturating_sub(1) as u32)))
        }
    }

    /// Downloads resident `d_logits` back to `logits_out` on demand.
    pub fn gpu_download_last_logits(&self, logits_out: &mut [f32]) -> Result<bool> {
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let bytes = std::mem::size_of_val(logits_out);
        if ws.stream.is_null() || ws.resident.d_logits == 0 || ws.resident.logits_cap < bytes {
            return Ok(false);
        }
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Ok(false);
            }
            if (self.fns.cu_memcpy_dtoh_async)(
                logits_out.as_mut_ptr() as *mut c_void,
                ws.resident.d_logits,
                bytes,
                ws.stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(ws.stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH/sync failed in gpu_download_last_logits",
                ));
            }
        }
        Ok(true)
    }

    /// Pre-allocates all single-token resident buffers, uploads `hidden_in` and `pos`, and starts
    /// CUDA stream capture for a full-model decode graph (`cuStreamBeginCapture`).
    ///
    /// Returns `Ok(true)` if capture started; caller must then run all layers via
    /// [`Self::gpu_forward_dense_layer`] and close with [`Self::gpu_finish_decode_graph_capture`].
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
        if gpu_profile_enabled() || hidden_in.len() != hidden_dim {
            return Ok(false);
        }
        let Some(begin_cap) = self.fns.cu_stream_begin_capture else {
            return Ok(false);
        };
        if self.fns.cu_stream_end_capture.is_none()
            || self.fns.cu_graph_instantiate_with_flags.is_none()
            || self.fns.cu_graph_launch.is_none()
            || self.fns.cu_graph_destroy.is_none()
        {
            return Ok(false);
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if ws.stream.is_null()
            || ws.resident.full_graph_disabled
            || ws.resident.kv_n_layers == 0
            || pos >= ws.resident.kv_max_seq_len
            || ws.resident.kv_head_dim > 128
            || (ws.resident.kv_mode.is_quantized() && ws.resident.kv_head_dim % 32 != 0)
            || (!ws.resident.kv_mode.is_quantized() && ws.resident.kv_head_dim % 4 != 0)
        {
            return Ok(false);
        }

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Ok(false);
            }
            let stream = ws.stream;
            let res = &mut ws.resident;
            if res.d_pos == 0 {
                let mut ptr: CUdeviceptr = 0;
                if (self.fns.cu_mem_alloc)(&mut ptr, 16) != CUDA_SUCCESS {
                    return Ok(false);
                }
                res.d_pos = ptr;
            }
            if res.d_argmax_part_val == 0
                && (self.fns.cu_mem_alloc)(&mut res.d_argmax_part_val, 128 * 4) != CUDA_SUCCESS
            {
                return Ok(false);
            }
            if res.d_argmax_part_idx == 0
                && (self.fns.cu_mem_alloc)(&mut res.d_argmax_part_idx, 128 * 4) != CUDA_SUCCESS
            {
                return Ok(false);
            }
            if res.d_argmax_tok == 0
                && (self.fns.cu_mem_alloc)(&mut res.d_argmax_tok, 16) != CUDA_SUCCESS
            {
                return Ok(false);
            }
            if let Some(alloc_h) = self.fns.cu_mem_alloc_host {
                if res.h_pinned_pos.is_null() {
                    let mut p = std::ptr::null_mut();
                    if alloc_h(&mut p, 16) == CUDA_SUCCESS && !p.is_null() {
                        res.h_pinned_pos = p as *mut u32;
                    }
                }
                if res.h_pinned_argmax.is_null() {
                    let mut p = std::ptr::null_mut();
                    if alloc_h(&mut p, 16) == CUDA_SUCCESS && !p.is_null() {
                        res.h_pinned_argmax = p as *mut u32;
                    }
                }
                if res.h_pinned_hidden_cap < hidden_dim {
                    if !res.h_pinned_hidden.is_null()
                        && let Some(free_h) = self.fns.cu_mem_free_host
                    {
                        let _ = free_h(res.h_pinned_hidden as *mut c_void);
                        res.h_pinned_hidden = std::ptr::null_mut();
                        res.h_pinned_hidden_cap = 0;
                    }
                    let mut p = std::ptr::null_mut();
                    if alloc_h(&mut p, hidden_dim * std::mem::size_of::<f32>()) == CUDA_SUCCESS
                        && !p.is_null()
                    {
                        res.h_pinned_hidden = p as *mut f32;
                        res.h_pinned_hidden_cap = hidden_dim;
                    }
                }
            }

            let max_k = hidden_dim.max(q_dim).max(ffn_dim);
            let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
            let n_heads_est = (q_dim / res.kv_head_dim.max(1)).max(1);
            let fa_part_bytes = n_heads_est.saturating_mul(2080).max(4096);
            if Self::ensure_device_buf(&self.fns, stream, &mut res.d_hidden, &mut res.hidden_cap, hidden_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, hidden_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_q, &mut res.q_cap, q_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_k, &mut res.k_cap, kv_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_v, &mut res.v_cap, kv_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, q_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, hidden_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_gate, &mut res.gate_cap, ffn_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_up, &mut res.up_cap, ffn_dim * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_logits, &mut res.logits_cap, vocab_size * 4, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_x_q8_1, &mut res.x_q8_1_cap, q8_bytes, 4096).is_err()
                || Self::ensure_device_buf(&self.fns, stream, &mut res.d_fa_partial, &mut res.fa_partial_cap, fa_part_bytes, 4096).is_err()
            {
                return Ok(false);
            }

            let pos_u32 = pos as u32;
            if (self.fns.cu_memcpy_htod_async)(
                res.d_hidden,
                hidden_in.as_ptr() as *const c_void,
                std::mem::size_of_val(hidden_in),
                stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_htod_async)(
                    res.d_pos,
                    (&pos_u32 as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                    stream,
                ) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
            {
                return Ok(false);
            }

            if begin_cap(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS {
                return Ok(false);
            }
            res.capturing_full_graph = true;
            res.full_graph_capture_aborted = false;
        }
        Ok(true)
    }

    /// Emits final RMSNorm + LM head + in-graph Argmax into the active full-model CUDA Graph capture,
    /// ends capture, instantiates `CUgraphExec`, executes it for the current token, and downloads outputs.
    pub fn gpu_finish_decode_graph_capture(
        &self,
        hidden_dim: usize,
        hidden_out: &mut [f32],
        lm_head: GpuLmHeadParams<'_>,
    ) -> Result<bool> {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !ws.resident.capturing_full_graph {
            return Ok(false);
        }
        let (Some(end_cap), Some(instantiate), Some(graph_launch), Some(graph_destroy)) = (
            self.fns.cu_stream_end_capture,
            self.fns.cu_graph_instantiate_with_flags,
            self.fns.cu_graph_launch,
            self.fns.cu_graph_destroy,
        ) else {
            ws.resident.capturing_full_graph = false;
            return Ok(false);
        };

        let vocab_size = lm_head.lm_head.n_rows;
        unsafe {
            let _ = (self.fns.cu_ctx_set_current)(self.context);
            let stream = ws.stream;

            if !ws.resident.full_graph_capture_aborted {
                let d_out_norm = Self::lookup_cached_f32_vec_only(&mut ws, lm_head.output_norm);
                let d_lm_w = Self::lookup_cached_weight_only(&mut ws, lm_head.lm_head);
                if let (Some(d_on), Some(d_lw)) = (d_out_norm, d_lm_w) {
                    let d_hidden = ws.resident.d_hidden;
                    let d_normed = ws.resident.d_normed;
                    let d_logits = ws.resident.d_logits;
                    let d_apv = ws.resident.d_argmax_part_val;
                    let d_api = ws.resident.d_argmax_part_idx;
                    let d_atok = ws.resident.d_argmax_tok;
                    let d_lm_xq8 = if self.prefer_dp4a()
                        && Self::supports_dp4a_cols(lm_head.lm_head.ggml_type, hidden_dim)
                        && ws.resident.d_x_q8_1 != 0
                    {
                        Some(ws.resident.d_x_q8_1)
                    } else {
                        None
                    };
                    let mut ok = if let Some(xq8) = d_lm_xq8
                        && hidden_dim % 32 == 0
                    {
                        self.launch_rmsnorm_q8_1(
                            stream,
                            d_normed,
                            d_hidden,
                            d_on,
                            xq8,
                            hidden_dim,
                            lm_head.eps,
                        )
                        .is_ok()
                    } else {
                        let r = self
                            .launch_rmsnorm(
                                stream,
                                d_normed,
                                d_hidden,
                                d_on,
                                1,
                                hidden_dim,
                                lm_head.eps,
                            )
                            .is_ok();
                        if r && let Some(xq8) = d_lm_xq8 {
                            self.launch_quantize_q8_1(stream, d_normed, xq8, hidden_dim)
                                .is_ok()
                        } else {
                            r
                        }
                    };
                    if ok {
                        ok = self
                            .launch_device_matmul_ex(
                                stream,
                                d_lw,
                                lm_head.lm_head.ggml_type,
                                d_normed,
                                d_logits,
                                vocab_size,
                                hidden_dim,
                                1,
                                None,
                                false,
                                d_lm_xq8,
                            )
                            .is_ok();
                    }
                    if ok && let Some(cap) = lm_head.final_logit_softcap && cap > 0.0 {
                        ok = self.launch_softcap_inplace(stream, d_logits, vocab_size, cap).is_ok();
                    }
                    if ok && d_apv != 0 && d_api != 0 && d_atok != 0 {
                        ok = self
                            .launch_argmax_f32(stream, d_logits, vocab_size, d_apv, d_api, d_atok)
                            .is_ok();
                    }
                    if !ok {
                        ws.resident.full_graph_capture_aborted = true;
                    }
                } else {
                    ws.resident.full_graph_capture_aborted = true;
                    ws.resident.full_graph_disabled = true;
                }
            }

            let mut raw_graph: CUgraph = std::ptr::null_mut();
            let end_rc = end_cap(stream, &mut raw_graph);
            let aborted = ws.resident.full_graph_capture_aborted;
            ws.resident.capturing_full_graph = false;
            ws.resident.full_graph_capture_aborted = false;

            if !aborted && end_rc == CUDA_SUCCESS && !raw_graph.is_null() {
                let mut exec: CUgraphExec = std::ptr::null_mut();
                let inst_rc = instantiate(&mut exec, raw_graph, 0);
                let _ = graph_destroy(raw_graph);
                if inst_rc == CUDA_SUCCESS && !exec.is_null() {
                    Self::destroy_full_decode_graph(&self.fns, &mut ws.resident);
                    let ptr_sig = Self::resident_ptr_sig(&ws.resident);
                    ws.resident.full_decode_graph = Some(GpuFullDecodeGraph {
                        exec,
                        hidden_dim,
                        vocab_size,
                        ptr_sig,
                    });
                    ws.resident.graph_captures = ws.resident.graph_captures.saturating_add(1);
                    if graph_launch(exec, stream) == CUDA_SUCCESS
                        && (self.fns.cu_memcpy_dtoh_async)(
                            hidden_out.as_mut_ptr() as *mut c_void,
                            ws.resident.d_hidden,
                            std::mem::size_of_val(hidden_out),
                            stream,
                        ) == CUDA_SUCCESS
                        && (self.fns.cu_memcpy_dtoh_async)(
                            lm_head.logits_out.as_mut_ptr() as *mut c_void,
                            ws.resident.d_logits,
                            std::mem::size_of_val(lm_head.logits_out),
                            stream,
                        ) == CUDA_SUCCESS
                        && (self.fns.cu_stream_synchronize)(stream) == CUDA_SUCCESS
                    {
                        ws.resident.graph_launches = ws.resident.graph_launches.saturating_add(1);
                        return Ok(true);
                    }
                    Self::destroy_full_decode_graph(&self.fns, &mut ws.resident);
                }
            } else if !raw_graph.is_null() {
                let _ = graph_destroy(raw_graph);
            }
            ws.resident.full_graph_disabled = true;
        }
        Ok(false)
    }

    /// Uploads the initial token/batch embedding matrix (`batch_size * hidden_dim`) to GPU VRAM
    /// asynchronously on the active CUDA stream (**zero stream synchronization**).
    pub fn gpu_begin_forward(
        &self,
        hidden_batch: &[f32],
        batch_size: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        let expected = batch_size.saturating_mul(hidden_dim);
        if batch_size == 0 || hidden_dim == 0 || hidden_batch.len() != expected {
            return Err(ComputeError::DimensionMismatch {
                context: "CudaAccelerator::gpu_begin_forward",
                expected,
                actual: hidden_batch.len(),
            });
        }
        let bytes = std::mem::size_of_val(hidden_batch);
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_begin_forward",
                ));
            }
            let stream = ws.stream;
            let res = &mut ws.resident;
            Self::ensure_device_buf(
                &self.fns,
                stream,
                &mut res.d_hidden,
                &mut res.hidden_cap,
                bytes,
                4096,
            )?;
            if (self.fns.cu_memcpy_htod_async)(
                res.d_hidden,
                hidden_batch.as_ptr() as *const c_void,
                bytes,
                stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyHtoDAsync d_hidden failed",
                ));
            }
        }
        Ok(())
    }

    /// Queues an entire dense Pre-Norm Transformer decoder block (`RMSNorm -> Q/K/V -> optional bias
    /// -> optional QK-Norm -> RoPE -> FP16 KV-Append -> Batched FlashAttention -> Wo -> Residual
    /// -> FFN RMSNorm -> Gate/Up -> SwiGLU -> Down -> Residual`) directly on GPU VRAM using the
    /// persistent non-blocking CUDA stream (**zero CPU↔GPU transfers and zero stream syncs**).
    pub fn gpu_forward_dense_layer(&self, p: &GpuDenseLayerParams<'_>) -> Result<()> {
        self.gpu_forward_dense_layer_with_kv_offset(p, 0)
    }

    /// Variant of [`Self::gpu_forward_dense_layer`] that offsets the GPU-resident KV-cache by
    /// `kv_base_offset` tokens, allowing multiple isolated concurrent user sessions to prefill
    /// directly into partitioned VRAM KV regions at full Tensor Core WMMA + FlashAttention-2 speed.
    pub fn gpu_forward_dense_layer_with_kv_offset(
        &self,
        p: &GpuDenseLayerParams<'_>,
        kv_base_offset: usize,
    ) -> Result<()> {
        let b = p.batch_size;
        let h = p.hidden_dim;
        let q_dim = p.n_heads.saturating_mul(p.head_dim);
        let kv_dim = p.n_kv_heads.saturating_mul(p.head_dim);
        let ffn_dim = p.w_gate.n_rows;

        if b == 0
            || h == 0
            || p.n_heads == 0
            || p.n_kv_heads == 0
            || p.head_dim == 0
            || p.head_dim > 256
            || (p.head_dim & 1) != 0
            || ffn_dim == 0
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_dense_layer invalid dimensions",
            ));
        }
        let expected_wq_rows = if p.has_q_gate {
            q_dim.saturating_mul(2)
        } else {
            q_dim
        };
        if p.wq.n_rows != expected_wq_rows
            || p.wq.n_cols != h
            || p.wk.n_rows != kv_dim
            || p.wk.n_cols != h
            || p.wv.n_rows != kv_dim
            || p.wv.n_cols != h
            || p.wo.n_rows != h
            || p.wo.n_cols != q_dim
            || p.w_gate.n_cols != h
            || p.w_up.n_rows != ffn_dim
            || p.w_up.n_cols != h
            || p.w_down.n_rows != h
            || p.w_down.n_cols != ffn_dim
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_dense_layer weight dimension mismatch",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if p.layer_idx >= ws.resident.kv_n_layers
            || ws.resident.kv_k_layers[p.layer_idx] == 0
            || ws.resident.kv_v_layers[p.layer_idx] == 0
            || p.n_kv_heads != ws.resident.kv_n_kv_heads
            || p.head_dim != ws.resident.kv_head_dim
            || kv_base_offset.saturating_add(p.start_pos).saturating_add(b) > ws.resident.kv_max_seq_len
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_dense_layer KV-cache not initialized or out of bounds",
            ));
        }

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_forward_dense_layer",
                ));
            }
            let stream = ws.stream;

            // Fast-path: Full-Model CUDA Graph Capture mode (`b == 1`, zero allocs, zero HtoD, zero syncs).
            if ws.resident.capturing_full_graph {
                if ws.resident.full_graph_capture_aborted {
                    return Ok(());
                }
                let kv_mode = ws.resident.kv_mode;
                let hd_ok = p.head_dim <= 128
                    && if kv_mode.is_quantized() {
                        p.head_dim % 32 == 0
                    } else {
                        p.head_dim % 4 == 0
                    };
                let max_k = h.max(q_dim).max(ffn_dim);
                let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
                let q_gate_ok = !p.has_q_gate
                    || (ws.resident.d_q_gate != 0
                        && ws.resident.q_gate_cap >= expected_wq_rows * 4
                        && ws.resident.d_attn_gate != 0
                        && ws.resident.attn_gate_cap >= q_dim * 4);
                let bufs_ok = b == 1
                    && hd_ok
                    && q_gate_ok
                    && ws.resident.d_pos != 0
                    && ws.resident.hidden_cap >= h * 4
                    && ws.resident.normed_cap >= h * 4
                    && ws.resident.q_cap >= q_dim * 4
                    && ws.resident.k_cap >= kv_dim * 4
                    && ws.resident.v_cap >= kv_dim * 4
                    && ws.resident.attn_out_cap >= q_dim * 4
                    && ws.resident.proj_out_cap >= h * 4
                    && ws.resident.gate_cap >= ffn_dim * 4
                    && ws.resident.up_cap >= ffn_dim * 4
                    && ws.resident.x_q8_1_cap >= q8_bytes;
                if !bufs_ok
                    || p.attn_softcap.is_some()
                    || p.attn_scale.is_some()
                    || p.sliding_window.is_some()
                {
                    ws.resident.full_graph_capture_aborted = true;
                    ws.resident.full_graph_disabled = true;
                    return Ok(());
                }

                let d_pos = ws.resident.d_pos;
                let d_hidden = ws.resident.d_hidden;
                let d_normed = ws.resident.d_normed;
                let d_q = ws.resident.d_q;
                let d_k = ws.resident.d_k;
                let d_v = ws.resident.d_v;
                let d_attn_out = ws.resident.d_attn_out;
                let d_proj_out = ws.resident.d_proj_out;
                let d_gate = ws.resident.d_gate;
                let d_up = ws.resident.d_up;
                let d_x_q8 = Some(ws.resident.d_x_q8_1);
                let d_fa_partial = if ws.resident.fa_partial_cap >= p.n_heads.saturating_mul(2080) {
                    ws.resident.d_fa_partial
                } else {
                    0
                };
                let kv_k = ws.resident.kv_k_layers[p.layer_idx];
                let kv_v = ws.resident.kv_v_layers[p.layer_idx];
                let kv_ks = if kv_mode.is_quantized() { ws.resident.kv_k_scales[p.layer_idx] } else { 0 };
                let kv_vs = if kv_mode.is_quantized() { ws.resident.kv_v_scales[p.layer_idx] } else { 0 };

                let (
                    Some(d_attn_norm),
                    Some(d_wq),
                    Some(d_wk),
                    Some(d_wv),
                    Some(d_wo),
                    Some(d_ffn_norm),
                    Some(d_wgate),
                    Some(d_wup),
                    Some(d_wdown),
                ) = (
                    Self::lookup_cached_f32_vec_only(&mut ws, p.attn_norm),
                    Self::lookup_cached_weight_only(&mut ws, p.wq),
                    Self::lookup_cached_weight_only(&mut ws, p.wk),
                    Self::lookup_cached_weight_only(&mut ws, p.wv),
                    Self::lookup_cached_weight_only(&mut ws, p.wo),
                    Self::lookup_cached_f32_vec_only(&mut ws, p.ffn_norm),
                    Self::lookup_cached_weight_only(&mut ws, p.w_gate),
                    Self::lookup_cached_weight_only(&mut ws, p.w_up),
                    Self::lookup_cached_weight_only(&mut ws, p.w_down),
                ) else {
                    ws.resident.full_graph_capture_aborted = true;
                    ws.resident.full_graph_disabled = true;
                    return Ok(());
                };
                let d_bq = match p.bq {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_bk = match p.bk {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_bv = match p.bv {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_qn = match p.q_norm {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_kn = match p.k_norm {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_bo = match p.bo {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_apn = match p.attn_post_norm {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_fpn = match p.ffn_post_norm {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => Some(ptr),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let d_q_gate = ws.resident.d_q_gate;
                let d_attn_gate = ws.resident.d_attn_gate;

                // Emit entire dense layer into the captured stream using dynamic `d_pos` & fused norm/q8 kernels.
                let qkv_dp4a = if self.prefer_dp4a()
                    && let Some(xq8) = d_x_q8
                    && (Self::supports_dp4a_cols(p.wq.ggml_type, h)
                        || Self::supports_dp4a_cols(p.wk.ggml_type, h)
                        || Self::supports_dp4a_cols(p.wv.ggml_type, h))
                {
                    Some(xq8)
                } else {
                    None
                };
                if let Some(xq8) = qkv_dp4a
                    && h % 32 == 0
                {
                    self.launch_rmsnorm_q8_1(stream, d_normed, d_hidden, d_attn_norm, xq8, h, p.eps)?;
                } else {
                    self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, 1, h, p.eps)?;
                    if let Some(xq8) = qkv_dp4a {
                        self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                    }
                }
                let d_q_dst = if p.has_q_gate { d_q_gate } else { d_q };
                self.launch_device_matmul_ex(
                    stream, d_wq, p.wq.ggml_type, d_normed, d_q_dst, expected_wq_rows, h, 1, None, false, qkv_dp4a,
                )?;
                self.launch_device_matmul_ex(
                    stream, d_wk, p.wk.ggml_type, d_normed, d_k, kv_dim, h, 1, None, false, qkv_dp4a,
                )?;
                self.launch_device_matmul_ex(
                    stream, d_wv, p.wv.ggml_type, d_normed, d_v, kv_dim, h, 1, None, false, qkv_dp4a,
                )?;
                if let Some(ptr) = d_bq {
                    self.launch_add_bias(stream, d_q_dst, ptr, expected_wq_rows, expected_wq_rows)?;
                }
                if p.has_q_gate {
                    self.launch_split_q_gate(stream, d_q_gate, d_q, d_attn_gate, 1, p.n_heads, p.head_dim)?;
                }
                if let Some(ptr) = d_bk {
                    self.launch_add_bias(stream, d_k, ptr, kv_dim, kv_dim)?;
                }
                if let Some(ptr) = d_bv {
                    self.launch_add_bias(stream, d_v, ptr, kv_dim, kv_dim)?;
                }
                if let Some(ptr) = d_qn {
                    let qn_len = p.q_norm.map_or(p.head_dim, |v| v.len);
                    self.launch_qk_norm(stream, d_q, ptr, qn_len, 1, p.n_heads, p.head_dim, p.eps)?;
                }
                if let Some(ptr) = d_kn {
                    let kn_len = p.k_norm.map_or(p.head_dim, |v| v.len);
                    self.launch_qk_norm(stream, d_k, ptr, kn_len, 1, p.n_kv_heads, p.head_dim, p.eps)?;
                }
                let active_dim = p.rope_dim.clamp(2, p.head_dim) & !1;
                let half_rope = active_dim / 2;
                let inv_freq_scale = if p.freq_scale > 0.0 { 1.0 / p.freq_scale } else { 1.0 };
                let inv_dim_log2_base = (-2.0 / active_dim as f32) * p.freq_base.log2();
                let is_neox: u32 = if p.is_neox { 1 } else { 0 };
                self.launch_rope_dpos(
                    stream, d_q, p.n_heads, p.head_dim, half_rope, d_pos, inv_freq_scale, inv_dim_log2_base, is_neox,
                )?;
                self.launch_rope_dpos(
                    stream, d_k, p.n_kv_heads, p.head_dim, half_rope, d_pos, inv_freq_scale, inv_dim_log2_base, is_neox,
                )?;
                self.launch_kv_append_dpos(
                    stream, kv_mode, kv_k, kv_ks, kv_v, kv_vs, d_k, d_v, kv_dim, d_pos,
                )?;
                self.launch_flash_attn_decode_dpos(
                    stream, kv_mode, d_q, kv_k, kv_ks, kv_v, kv_vs, d_attn_out, p.n_heads, p.n_kv_heads, p.head_dim, d_pos, d_fa_partial,
                )?;
                if p.has_q_gate {
                    self.launch_mul_sigmoid_inplace(stream, d_attn_out, d_attn_gate, q_dim)?;
                }
                let wo_dp4a = if self.prefer_dp4a()
                    && let Some(xq8) = d_x_q8
                    && Self::supports_dp4a_cols(p.wo.ggml_type, q_dim)
                {
                    self.launch_quantize_q8_1(stream, d_attn_out, xq8, q_dim)?;
                    Some(xq8)
                } else {
                    None
                };
                self.launch_device_matmul_ex(
                    stream, d_wo, p.wo.ggml_type, d_attn_out, d_proj_out, h, q_dim, 1, None, false, wo_dp4a,
                )?;
                if let Some(ptr) = d_bo {
                    self.launch_add_bias(stream, d_proj_out, ptr, h, h)?;
                }
                let gu_dp4a = if self.prefer_dp4a()
                    && let Some(xq8) = d_x_q8
                    && (Self::supports_dp4a_cols(p.w_gate.ggml_type, h)
                        || Self::supports_dp4a_cols(p.w_up.ggml_type, h))
                {
                    Some(xq8)
                } else {
                    None
                };
                if d_apn.is_none()
                    && h % 32 == 0
                    && let Some(xq8) = gu_dp4a
                {
                    self.launch_add_rmsnorm_q8_1(
                        stream,
                        d_hidden,
                        d_proj_out,
                        d_ffn_norm,
                        d_normed,
                        xq8,
                        h,
                        p.eps,
                    )?;
                } else {
                    if let Some(apn_ptr) = d_apn {
                        self.launch_rmsnorm(stream, d_normed, d_proj_out, apn_ptr, 1, h, p.eps)?;
                        self.launch_add_inplace(stream, d_hidden, d_normed, h)?;
                    } else {
                        self.launch_add_inplace(stream, d_hidden, d_proj_out, h)?;
                    }
                    self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, 1, h, p.eps)?;
                    if let Some(xq8) = gu_dp4a {
                        self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                    }
                }
                self.launch_device_matmul_ex(
                    stream, d_wgate, p.w_gate.ggml_type, d_normed, d_gate, ffn_dim, h, 1, None, false, gu_dp4a,
                )?;
                self.launch_device_matmul_ex(
                    stream, d_wup, p.w_up.ggml_type, d_normed, d_up, ffn_dim, h, 1, None, false, gu_dp4a,
                )?;
                let down_dp4a = if self.prefer_dp4a()
                    && let Some(xq8) = d_x_q8
                    && Self::supports_dp4a_cols(p.w_down.ggml_type, ffn_dim)
                {
                    Some(xq8)
                } else {
                    None
                };
                if !p.use_geglu
                    && ffn_dim % 32 == 0
                    && let Some(xq8) = down_dp4a
                {
                    self.launch_swiglu_q8_1(stream, d_gate, d_up, xq8, ffn_dim)?;
                } else {
                    let mut a_g = d_gate;
                    let mut a_u = d_up;
                    let mut a_n = ffn_dim as u32;
                    let mut params: [*mut c_void; 3] = [
                        (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_n as *mut u32) as *mut c_void,
                    ];
                    let act_fn = if p.use_geglu {
                        self.fn_geglu_inplace_f32
                    } else {
                        self.fn_swiglu_inplace_f32
                    };
                    if (self.fns.cu_launch_kernel)(
                        act_fn,
                        (ffn_dim as u32).div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig(
                            "CUDA cuLaunchKernel swiglu/geglu failed in graph capture",
                        ));
                    }
                    if let Some(xq8) = down_dp4a {
                        self.launch_quantize_q8_1(stream, d_gate, xq8, ffn_dim)?;
                    }
                }
                self.launch_device_matmul_ex(
                    stream, d_wdown, p.w_down.ggml_type, d_gate, d_proj_out, h, ffn_dim, 1, None, false, down_dp4a,
                )?;
                if let Some(fpn_ptr) = d_fpn {
                    self.launch_rmsnorm(stream, d_normed, d_proj_out, fpn_ptr, 1, h, p.eps)?;
                    self.launch_add_inplace(stream, d_hidden, d_normed, h)?;
                } else {
                    self.launch_add_inplace(stream, d_hidden, d_proj_out, h)?;
                }
                return Ok(());
            }

            let hidden_bytes = b * h * 4;
            let q_bytes = b * q_dim * 4;
            let kv_bytes = b * kv_dim * 4;
            let ffn_bytes = b * ffn_dim * 4;

            let (
                d_hidden,
                d_normed,
                d_q,
                d_k,
                d_v,
                d_attn_out,
                d_proj_out,
                d_gate,
                d_up,
                kv_k,
                kv_v,
                kv_ks,
                kv_vs,
                kv_mode,
                tc_bufs,
                d_x_q8,
            ) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_normed,
                    &mut res.normed_cap,
                    hidden_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_q,
                    &mut res.q_cap,
                    q_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_k,
                    &mut res.k_cap,
                    kv_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_v,
                    &mut res.v_cap,
                    kv_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_attn_out,
                    &mut res.attn_out_cap,
                    q_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_proj_out,
                    &mut res.proj_out_cap,
                    hidden_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_gate,
                    &mut res.gate_cap,
                    ffn_bytes,
                    4096,
                )?;
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_up,
                    &mut res.up_cap,
                    ffn_bytes,
                    4096,
                )?;
                if p.has_q_gate {
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_q_gate,
                        &mut res.q_gate_cap,
                        q_bytes.saturating_mul(2),
                        4096,
                    )?;
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_attn_gate,
                        &mut res.attn_gate_cap,
                        q_bytes,
                        4096,
                    )?;
                }
                let kv_mode = res.kv_mode;
                let kv_data_off = (kv_base_offset * kv_mode.data_bytes_per_pos(kv_dim)) as u64;
                let kv_scale_off = (kv_base_offset * kv_mode.scale_bytes_per_pos(kv_dim)) as u64;
                let kv_ks = if kv_mode.is_quantized() { res.kv_k_scales[p.layer_idx] + kv_scale_off } else { 0 };
                let kv_vs = if kv_mode.is_quantized() { res.kv_v_scales[p.layer_idx] + kv_scale_off } else { 0 };
                let max_k = h.max(q_dim).max(ffn_dim);
                let tc_bufs = self.prepare_tc_gemm_ctx(stream, res, b, max_k);
                let d_x_q8 = if b == 1 {
                    let max_k = h.max(q_dim).max(ffn_dim);
                    let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
                    if Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_x_q8_1,
                        &mut res.x_q8_1_cap,
                        q8_bytes,
                        4096,
                    )
                    .is_ok()
                    {
                        Some(res.d_x_q8_1)
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    res.d_hidden,
                    res.d_normed,
                    res.d_q,
                    res.d_k,
                    res.d_v,
                    res.d_attn_out,
                    res.d_proj_out,
                    res.d_gate,
                    res.d_up,
                    res.kv_k_layers[p.layer_idx] + kv_data_off,
                    res.kv_v_layers[p.layer_idx] + kv_data_off,
                    kv_ks,
                    kv_vs,
                    kv_mode,
                    tc_bufs,
                    d_x_q8,
                )
            };

            let prof = gpu_profile_enabled();
            let prof_mark = |slot: &mut u64, t_prev: &mut std::time::Instant| {
                if prof {
                    let _ = (self.fns.cu_stream_synchronize)(stream);
                    let now = std::time::Instant::now();
                    *slot = slot.saturating_add(now.duration_since(*t_prev).as_micros() as u64);
                    *t_prev = now;
                }
            };
            let mut t_stage = if prof {
                let _ = (self.fns.cu_stream_synchronize)(stream);
                ws.resident.profile.layer_calls += 1;
                std::time::Instant::now()
            } else {
                std::time::Instant::now()
            };

            // 1–2. Fused Pre-Attention RMSNorm (+ Q8_1 when single-token dp4a) & Q/K/V Projections
            let d_attn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.attn_norm)?;
            let qkv_dp4a = if self.prefer_dp4a()
                && let Some(xq8) = d_x_q8
                && (Self::supports_dp4a_cols(p.wq.ggml_type, h)
                    || Self::supports_dp4a_cols(p.wk.ggml_type, h)
                    || Self::supports_dp4a_cols(p.wv.ggml_type, h))
            {
                Some(xq8)
            } else {
                None
            };
            if b == 1
                && h % 32 == 0
                && let Some(xq8) = qkv_dp4a
            {
                self.launch_rmsnorm_q8_1(stream, d_normed, d_hidden, d_attn_norm, xq8, h, p.eps)?;
                prof_mark(&mut ws.resident.profile.rmsnorm_us, &mut t_stage);
            } else {
                self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, b, h, p.eps)?;
                prof_mark(&mut ws.resident.profile.rmsnorm_us, &mut t_stage);
                if let Some(xq8) = qkv_dp4a {
                    self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                }
            }
            let d_q_dst = if p.has_q_gate {
                ws.resident.d_q_gate
            } else {
                d_q
            };
            let d_wq = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wq)?;
            let q_used_tc = self.launch_device_matmul_ex(
                stream, d_wq, p.wq.ggml_type, d_normed, d_q_dst, expected_wq_rows, h, b, tc_bufs, false, qkv_dp4a,
            )?;
            let d_wk = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wk)?;
            let k_used_tc = self.launch_device_matmul_ex(
                stream, d_wk, p.wk.ggml_type, d_normed, d_k, kv_dim, h, b, tc_bufs, q_used_tc, qkv_dp4a,
            )?;
            let d_wv = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wv)?;
            self.launch_device_matmul_ex(
                stream, d_wv, p.wv.ggml_type, d_normed, d_v, kv_dim, h, b, tc_bufs, q_used_tc || k_used_tc, qkv_dp4a,
            )?;
            prof_mark(&mut ws.resident.profile.qkv_us, &mut t_stage);

            // 3. Optional Q / K / V Biases + Gated-Q split (`d_q_gate` -> `d_q` + `d_attn_gate`)
            if let Some(bq) = p.bq {
                let d_bq = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bq)?;
                self.launch_add_bias(stream, d_q_dst, d_bq, b * expected_wq_rows, expected_wq_rows)?;
            }
            if p.has_q_gate {
                let d_qg = ws.resident.d_q_gate;
                let d_ag = ws.resident.d_attn_gate;
                self.launch_split_q_gate(stream, d_qg, d_q, d_ag, b, p.n_heads, p.head_dim)?;
            }
            if let Some(bk) = p.bk {
                let d_bk = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bk)?;
                self.launch_add_bias(stream, d_k, d_bk, b * kv_dim, kv_dim)?;
            }
            if let Some(bv) = p.bv {
                let d_bv = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bv)?;
                self.launch_add_bias(stream, d_v, d_bv, b * kv_dim, kv_dim)?;
            }

            // 4. Optional QK-Norm (Qwen3 / Gemma-3 / OLMoE / Cohere)
            if let Some(qn) = p.q_norm {
                let d_qn = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, qn)?;
                self.launch_qk_norm(stream, d_q, d_qn, qn.len, b, p.n_heads, p.head_dim, p.eps)?;
            }
            if let Some(kn) = p.k_norm {
                let d_kn = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, kn)?;
                self.launch_qk_norm(stream, d_k, d_kn, kn.len, b, p.n_kv_heads, p.head_dim, p.eps)?;
            }

            // 5. RoPE on Q and K
            let active_dim = p.rope_dim.clamp(2, p.head_dim) & !1;
            let half_rope = active_dim / 2;
            let inv_freq_scale = if p.freq_scale > 0.0 {
                1.0 / p.freq_scale
            } else {
                1.0
            };
            let inv_dim_log2_base = (-2.0 / active_dim as f32) * p.freq_base.log2();
            let is_neox: u32 = if p.is_neox { 1 } else { 0 };
            self.launch_rope(
                stream,
                d_q,
                b,
                p.n_heads,
                p.head_dim,
                half_rope,
                p.start_pos,
                inv_freq_scale,
                inv_dim_log2_base,
                is_neox,
            )?;
            self.launch_rope(
                stream,
                d_k,
                b,
                p.n_kv_heads,
                p.head_dim,
                half_rope,
                p.start_pos,
                inv_freq_scale,
                inv_dim_log2_base,
                is_neox,
            )?;
            prof_mark(&mut ws.resident.profile.qk_norm_rope_us, &mut t_stage);

            // 6. Append K, V to GPU-Resident KV-Cache (F16 / Q8_0 / Q4_0 / TurboQuant)
            self.launch_kv_append_batch_mode(
                stream, kv_mode, kv_k, kv_ks, kv_v, kv_vs, d_k, d_v, kv_dim, p.start_pos, b,
            )?;

            prof_mark(&mut ws.resident.profile.kv_append_us, &mut t_stage);

            // 7. Batched Causal FlashAttention directly from GPU-Resident KV-Cache
            let needs_ext_fa =
                p.attn_scale.is_some() || p.attn_softcap.is_some() || p.sliding_window.is_some();
            if needs_ext_fa {
                if kv_mode.is_quantized() {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA extended FlashAttention (softcap/scale/sliding-window) requires FP16 KV-cache",
                    ));
                }
                let fa_scale = p.attn_scale.unwrap_or(1.0f32 / (p.head_dim as f32).sqrt());
                let fa_softcap = p.attn_softcap.unwrap_or(0.0);
                let fa_win = p.sliding_window.unwrap_or(0);
                self.launch_flash_attn_f16_batch_ext(
                    stream, d_q, kv_k, kv_v, d_attn_out, p.n_heads, p.n_kv_heads, p.head_dim,
                    p.start_pos, b, fa_scale, fa_softcap, fa_win,
                )?;
            } else {
                let mut ran_vec_decode_fa = false;
                if b == 1
                    && p.head_dim <= 128
                    && ((kv_mode.is_quantized() && p.head_dim % 32 == 0)
                        || (!kv_mode.is_quantized() && p.head_dim % 4 == 0))
                {
                    if ws.resident.d_pos == 0 {
                        let mut ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut ptr, 16) == CUDA_SUCCESS {
                            ws.resident.d_pos = ptr;
                        }
                    }
                    if ws.resident.d_pos != 0 {
                        ws.resident.h_pos_staging = p.start_pos as u32;
                        let d_pos = ws.resident.d_pos;
                        if (self.fns.cu_memcpy_htod_async)(
                            d_pos,
                            (&ws.resident.h_pos_staging as *const u32) as *const c_void,
                            std::mem::size_of::<u32>(),
                            stream,
                        ) != CUDA_SUCCESS
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA HtoD d_pos failed in decode flash_attn",
                            ));
                        }
                        let d_fa_part = {
                            let need = p.n_heads.saturating_mul(2080).max(4096);
                            let res = &mut ws.resident;
                            if Self::ensure_device_buf(
                                &self.fns,
                                stream,
                                &mut res.d_fa_partial,
                                &mut res.fa_partial_cap,
                                need,
                                4096,
                            )
                            .is_ok()
                            {
                                res.d_fa_partial
                            } else {
                                0
                            }
                        };
                        self.launch_flash_attn_decode_dpos(
                            stream, kv_mode, d_q, kv_k, kv_ks, kv_v, kv_vs, d_attn_out, p.n_heads,
                            p.n_kv_heads, p.head_dim, d_pos, d_fa_part,
                        )?;
                        ran_vec_decode_fa = true;
                    }
                }
                if !ran_vec_decode_fa {
                    self.launch_flash_attn_batch_mode(
                        stream, kv_mode, d_q, kv_k, kv_ks, kv_v, kv_vs, d_attn_out, p.n_heads,
                        p.n_kv_heads, p.head_dim, p.start_pos, b,
                    )?;
                }
            }

            if p.has_q_gate {
                let d_ag = ws.resident.d_attn_gate;
                self.launch_mul_sigmoid_inplace(stream, d_attn_out, d_ag, b * q_dim)?;
            }

            prof_mark(&mut ws.resident.profile.flash_attn_us, &mut t_stage);

            // 8–12. Post-Attention Output Projection + Residual + Full SwiGLU FFN Block
            // Only pre-resolve + CUDA-Graph-capture when ALL 4 weight matrices live in `vram_cache`.
            // Streaming layers that spill onto `d_w_scratch` MUST resolve each weight right before
            // its own matmul so `d_w_scratch` is never overwritten while an earlier kernel is queued.
            let d_bo = if let Some(bo) = p.bo {
                Some(Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bo)?)
            } else {
                None
            };
            let d_ffn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ffn_norm)?;
            let d_attn_post_norm = if let Some(apn) = p.attn_post_norm {
                Some(Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, apn)?)
            } else {
                None
            };
            let d_ffn_post_norm = if let Some(fpn) = p.ffn_post_norm {
                Some(Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, fpn)?)
            } else {
                None
            };
            let cached_wo = Self::try_resolve_cached_weight_ptr(&self.fns, &mut ws, p.wo)?;
            let cached_wgate = Self::try_resolve_cached_weight_ptr(&self.fns, &mut ws, p.w_gate)?;
            let cached_wup = Self::try_resolve_cached_weight_ptr(&self.fns, &mut ws, p.w_up)?;
            let cached_wdown = Self::try_resolve_cached_weight_ptr(&self.fns, &mut ws, p.w_down)?;
            let ffn_act_fn = if p.use_geglu {
                self.fn_geglu_inplace_f32
            } else {
                self.fn_swiglu_inplace_f32
            };

            if let (Some(d_wo), Some(d_wgate), Some(d_wup), Some(d_wdown)) =
                (cached_wo, cached_wgate, cached_wup, cached_wdown)
            {
                let emit_post_attn_ffn = || -> Result<()> {
                    let wo_dp4a = if self.prefer_dp4a()
                        && let Some(xq8) = d_x_q8
                        && Self::supports_dp4a_cols(p.wo.ggml_type, q_dim)
                    {
                        self.launch_quantize_q8_1(stream, d_attn_out, xq8, q_dim)?;
                        Some(xq8)
                    } else {
                        None
                    };
                    self.launch_device_matmul_ex(
                        stream, d_wo, p.wo.ggml_type, d_attn_out, d_proj_out, h, q_dim, b, tc_bufs, false, wo_dp4a,
                    )?;
                    if let Some(bo_ptr) = d_bo {
                        self.launch_add_bias(stream, d_proj_out, bo_ptr, b * h, h)?;
                    }
                    let gu_dp4a = if self.prefer_dp4a()
                        && let Some(xq8) = d_x_q8
                        && (Self::supports_dp4a_cols(p.w_gate.ggml_type, h)
                            || Self::supports_dp4a_cols(p.w_up.ggml_type, h))
                    {
                        Some(xq8)
                    } else {
                        None
                    };
                    if b == 1
                        && d_attn_post_norm.is_none()
                        && h % 32 == 0
                        && let Some(xq8) = gu_dp4a
                    {
                        self.launch_add_rmsnorm_q8_1(
                            stream, d_hidden, d_proj_out, d_ffn_norm, d_normed, xq8, h, p.eps,
                        )?;
                    } else {
                        if let Some(apn_ptr) = d_attn_post_norm {
                            self.launch_rmsnorm(stream, d_normed, d_proj_out, apn_ptr, b, h, p.eps)?;
                            self.launch_add_inplace(stream, d_hidden, d_normed, b * h)?;
                        } else {
                            self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;
                        }
                        self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, b, h, p.eps)?;
                        if let Some(xq8) = gu_dp4a {
                            self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                        }
                    }
                    let gate_used_tc = self.launch_device_matmul_ex(
                        stream, d_wgate, p.w_gate.ggml_type, d_normed, d_gate, ffn_dim, h, b, tc_bufs, false, gu_dp4a,
                    )?;
                    self.launch_device_matmul_ex(
                        stream, d_wup, p.w_up.ggml_type, d_normed, d_up, ffn_dim, h, b, tc_bufs, gate_used_tc, gu_dp4a,
                    )?;
                    let down_dp4a = if self.prefer_dp4a()
                        && let Some(xq8) = d_x_q8
                        && Self::supports_dp4a_cols(p.w_down.ggml_type, ffn_dim)
                    {
                        Some(xq8)
                    } else {
                        None
                    };
                    if b == 1
                        && !p.use_geglu
                        && ffn_dim % 32 == 0
                        && let Some(xq8) = down_dp4a
                    {
                        self.launch_swiglu_q8_1(stream, d_gate, d_up, xq8, ffn_dim)?;
                    } else {
                        let mut a_g = d_gate;
                        let mut a_u = d_up;
                        let mut a_n = (b * ffn_dim) as u32;
                        let mut params: [*mut c_void; 3] = [
                            (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_n as *mut u32) as *mut c_void,
                        ];
                        let grid_x = ((b * ffn_dim) as u32).div_ceil(256).max(1);
                        if (self.fns.cu_launch_kernel)(
                            ffn_act_fn,
                            grid_x,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ) != CUDA_SUCCESS
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuLaunchKernel swiglu/geglu failed",
                            ));
                        }
                        if let Some(xq8) = down_dp4a {
                            self.launch_quantize_q8_1(stream, d_gate, xq8, ffn_dim)?;
                        }
                    }
                    self.launch_device_matmul_ex(
                        stream, d_wdown, p.w_down.ggml_type, d_gate, d_proj_out, h, ffn_dim, b, tc_bufs, false, down_dp4a,
                    )?;
                    if let Some(fpn_ptr) = d_ffn_post_norm {
                        self.launch_rmsnorm(stream, d_normed, d_proj_out, fpn_ptr, b, h, p.eps)?;
                        self.launch_add_inplace(stream, d_hidden, d_normed, b * h)?;
                    } else {
                        self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;
                    }
                    Ok(())
                };

                // On single-token decode (`b == 1`) with a non-null stream and CUDA Graph driver APIs,
                // capture & replay Steps 8–12 (7–8 kernels) as a single `cuGraphLaunch` submission.
                let mut ran_via_graph = false;
                if b == 1
                    && !stream.is_null()
                    && let (
                        Some(begin_cap),
                        Some(end_cap),
                        Some(instantiate),
                        Some(graph_launch),
                        Some(graph_destroy),
                    ) = (
                        self.fns.cu_stream_begin_capture,
                        self.fns.cu_stream_end_capture,
                        self.fns.cu_graph_instantiate_with_flags,
                        self.fns.cu_graph_launch,
                        self.fns.cu_graph_destroy,
                    )
                {
                    let mut sig: u64 = 0xcbf2_9ce4_8422_2325;
                    for v in [
                        d_hidden,
                        d_attn_out,
                        d_proj_out,
                        d_normed,
                        d_gate,
                        d_up,
                        d_wo,
                        d_bo.unwrap_or(0),
                        d_attn_post_norm.unwrap_or(0),
                        d_ffn_norm,
                        d_ffn_post_norm.unwrap_or(0),
                        d_wgate,
                        d_wup,
                        d_wdown,
                        d_x_q8.unwrap_or(0),
                        p.use_geglu as u64,
                        h as u64,
                        q_dim as u64,
                        ffn_dim as u64,
                    ] {
                        sig ^= v;
                        sig = sig.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    let gkey = (p.layer_idx, sig);
                    if let Some(&exec) = ws.resident.ffn_graphs.get(&gkey) {
                        if graph_launch(exec, stream) == CUDA_SUCCESS {
                            ws.resident.graph_launches = ws.resident.graph_launches.saturating_add(1);
                            ran_via_graph = true;
                        }
                    } else if begin_cap(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS {
                        let emit_res = emit_post_attn_ffn();
                        let mut raw_graph: CUgraph = std::ptr::null_mut();
                        let end_rc = end_cap(stream, &mut raw_graph);
                        if emit_res.is_ok() && end_rc == CUDA_SUCCESS && !raw_graph.is_null() {
                            let mut exec: CUgraphExec = std::ptr::null_mut();
                            let inst_rc = instantiate(&mut exec, raw_graph, 0);
                            let _ = graph_destroy(raw_graph);
                            if inst_rc == CUDA_SUCCESS && !exec.is_null() {
                                if ws.resident.ffn_graphs.len() >= 128
                                    && let Some(destroy_exec) = self.fns.cu_graph_exec_destroy
                                {
                                    for (_, old) in ws.resident.ffn_graphs.drain() {
                                        let _ = destroy_exec(old);
                                    }
                                }
                                ws.resident.ffn_graphs.insert(gkey, exec);
                                ws.resident.graph_captures =
                                    ws.resident.graph_captures.saturating_add(1);
                                if graph_launch(exec, stream) == CUDA_SUCCESS {
                                    ws.resident.graph_launches =
                                        ws.resident.graph_launches.saturating_add(1);
                                    ran_via_graph = true;
                                }
                            }
                        } else if !raw_graph.is_null() {
                            let _ = graph_destroy(raw_graph);
                        }
                    }
                }

                if !ran_via_graph {
                    emit_post_attn_ffn()?;
                }
            } else {
                // Streaming layer path: resolve each non-cached weight immediately before its
                // matmul so sequential stream ordering protects `d_w_scratch` from overwrites.
                let d_wo = match cached_wo {
                    Some(ptr) => ptr,
                    None => Self::upload_scratch_w(&self.fns, &mut ws, p.wo.bytes)?,
                };
                self.launch_device_matmul(
                    stream,
                    d_wo,
                    p.wo.ggml_type,
                    d_attn_out,
                    d_proj_out,
                    h,
                    q_dim,
                    b,
                    tc_bufs,
                )?;
                if let Some(bo_ptr) = d_bo {
                    self.launch_add_bias(stream, d_proj_out, bo_ptr, b * h, h)?;
                }
                if let Some(apn_ptr) = d_attn_post_norm {
                    self.launch_rmsnorm(stream, d_normed, d_proj_out, apn_ptr, b, h, p.eps)?;
                    self.launch_add_inplace(stream, d_hidden, d_normed, b * h)?;
                } else {
                    self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;
                }
                self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, b, h, p.eps)?;

                let d_wgate = match cached_wgate {
                    Some(ptr) => ptr,
                    None => Self::upload_scratch_w(&self.fns, &mut ws, p.w_gate.bytes)?,
                };
                self.launch_device_matmul(
                    stream,
                    d_wgate,
                    p.w_gate.ggml_type,
                    d_normed,
                    d_gate,
                    ffn_dim,
                    h,
                    b,
                    tc_bufs,
                )?;

                let d_wup = match cached_wup {
                    Some(ptr) => ptr,
                    None => Self::upload_scratch_w(&self.fns, &mut ws, p.w_up.bytes)?,
                };
                self.launch_device_matmul(
                    stream,
                    d_wup,
                    p.w_up.ggml_type,
                    d_normed,
                    d_up,
                    ffn_dim,
                    h,
                    b,
                    tc_bufs,
                )?;
                {
                    let mut a_g = d_gate;
                    let mut a_u = d_up;
                    let mut a_n = (b * ffn_dim) as u32;
                    let mut params: [*mut c_void; 3] = [
                        (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_n as *mut u32) as *mut c_void,
                    ];
                    let grid_x = ((b * ffn_dim) as u32).div_ceil(256).max(1);
                    if (self.fns.cu_launch_kernel)(
                        ffn_act_fn,
                        grid_x,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig(
                            "CUDA cuLaunchKernel swiglu/geglu failed",
                        ));
                    }
                }

                let d_wdown = match cached_wdown {
                    Some(ptr) => ptr,
                    None => Self::upload_scratch_w(&self.fns, &mut ws, p.w_down.bytes)?,
                };
                self.launch_device_matmul(
                    stream,
                    d_wdown,
                    p.w_down.ggml_type,
                    d_gate,
                    d_proj_out,
                    h,
                    ffn_dim,
                    b,
                    tc_bufs,
                )?;
                if let Some(fpn_ptr) = d_ffn_post_norm {
                    self.launch_rmsnorm(stream, d_normed, d_proj_out, fpn_ptr, b, h, p.eps)?;
                    self.launch_add_inplace(stream, d_hidden, d_normed, b * h)?;
                } else {
                    self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;
                }
            }
            prof_mark(&mut ws.resident.profile.post_attn_ffn_us, &mut t_stage);
        }

        Ok(())
    }

    /// Finalizes a GPU-resident forward pass: optionally computes final `output_norm` + `lm_head`
    /// directly on GPU for the last batch row, copies `hidden_out` (either last row `hidden_dim` or
    /// full `batch_size * hidden_dim`) and optional `logits_out` back to host RAM, and executes the
    /// **single per-forward-pass `cuStreamSynchronize`**.
    pub fn gpu_finish_forward(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        hidden_out: &mut [f32],
        lm_head: Option<GpuLmHeadParams<'_>>,
    ) -> Result<()> {
        if batch_size == 0 || hidden_dim == 0 {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_finish_forward invalid dimensions",
            ));
        }
        let copy_all = hidden_out.len() == batch_size.saturating_mul(hidden_dim);
        if !copy_all && hidden_out.len() != hidden_dim {
            return Err(ComputeError::DimensionMismatch {
                context: "CudaAccelerator::gpu_finish_forward hidden_out",
                expected: hidden_dim,
                actual: hidden_out.len(),
            });
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_finish_forward",
                ));
            }
            let stream = ws.stream;
            let last_row_off = ((batch_size - 1) * hidden_dim * 4) as u64;
            let last_row_ptr = ws.resident.d_hidden + last_row_off;

            if copy_all {
                if (self.fns.cu_memcpy_dtoh_async)(
                    hidden_out.as_mut_ptr() as *mut c_void,
                    ws.resident.d_hidden,
                    std::mem::size_of_val(hidden_out),
                    stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemcpyDtoHAsync d_hidden (all) failed",
                    ));
                }
            } else if (self.fns.cu_memcpy_dtoh_async)(
                hidden_out.as_mut_ptr() as *mut c_void,
                last_row_ptr,
                std::mem::size_of_val(hidden_out),
                stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyDtoHAsync d_hidden (last) failed",
                ));
            }

            if let Some(lm) = lm_head {
                let prof = gpu_profile_enabled();
                let t_lm = if prof {
                    let _ = (self.fns.cu_stream_synchronize)(stream);
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let vocab_size = lm.lm_head.n_rows;
                if lm.lm_head.n_cols != hidden_dim || lm.logits_out.len() != vocab_size {
                    return Err(ComputeError::DimensionMismatch {
                        context: "CudaAccelerator::gpu_finish_forward logits_out",
                        expected: vocab_size,
                        actual: lm.logits_out.len(),
                    });
                }
                let (d_normed, d_logits, d_lm_xq8) = {
                    let res = &mut ws.resident;
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_normed,
                        &mut res.normed_cap,
                        hidden_dim * 4,
                        4096,
                    )?;
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_logits,
                        &mut res.logits_cap,
                        vocab_size * 4,
                        4096,
                    )?;
                    let lm_xq8 = if Self::supports_dp4a_cols(lm.lm_head.ggml_type, hidden_dim)
                    {
                        let q8_bytes = (hidden_dim / 32) * 36;
                        if Self::ensure_device_buf(
                            &self.fns,
                            stream,
                            &mut res.d_x_q8_1,
                            &mut res.x_q8_1_cap,
                            q8_bytes,
                            4096,
                        )
                        .is_ok()
                        {
                            Some(res.d_x_q8_1)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (res.d_normed, res.d_logits, lm_xq8)
                };

                let d_out_norm =
                    Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, lm.output_norm)?;
                self.launch_rmsnorm(stream, d_normed, last_row_ptr, d_out_norm, 1, hidden_dim, lm.eps)?;
                if let Some(xq8) = d_lm_xq8 {
                    self.launch_quantize_q8_1(stream, d_normed, xq8, hidden_dim)?;
                }

                if let Some(d_lm_w) =
                    Self::try_resolve_cached_weight_ptr(&self.fns, &mut ws, lm.lm_head)?
                {
                    self.launch_device_matmul_ex(
                        stream,
                        d_lm_w,
                        lm.lm_head.ggml_type,
                        d_normed,
                        d_logits,
                        vocab_size,
                        hidden_dim,
                        1,
                        None,
                        false,
                        d_lm_xq8,
                    )?;
                } else {
                    // Stream huge non-cached `lm_head` matrices (e.g., 487 MiB on Qwen3 152K vocab)
                    // in <= 64 MiB row-aligned slices so `d_w_scratch` stays compact and never
                    // triggers VRAM OOM or evicts hundreds of MiB of resident Transformer layers.
                    let row_bytes = row_byte_size(lm.lm_head.ggml_type, hidden_dim)?;
                    let max_chunk_bytes = 64 * 1024 * 1024usize;
                    let chunk_rows = (max_chunk_bytes / row_bytes.max(1)).max(1).min(vocab_size);
                    let mut row_start = 0usize;
                    while row_start < vocab_size {
                        let rows = (vocab_size - row_start).min(chunk_rows);
                        let byte_start = row_start * row_bytes;
                        let byte_end = byte_start + rows * row_bytes;
                        let slice = lm.lm_head.bytes.get(byte_start..byte_end).ok_or(
                            ComputeError::InvalidBufferSize {
                                context: "CudaAccelerator::gpu_finish_forward lm_head slice",
                                expected: byte_end,
                                actual: lm.lm_head.bytes.len(),
                            },
                        )?;
                        let d_chunk = Self::upload_scratch_w(&self.fns, &mut ws, slice)?;
                        let d_logits_off = d_logits + (row_start * std::mem::size_of::<f32>()) as u64;
                        self.launch_device_matmul(
                            stream,
                            d_chunk,
                            lm.lm_head.ggml_type,
                            d_normed,
                            d_logits_off,
                            rows,
                            hidden_dim,
                            1,
                            None,
                        )?;
                        row_start += rows;
                    }
                }

                if let Some(cap) = lm.final_logit_softcap && cap > 0.0 {
                    self.launch_softcap_inplace(stream, d_logits, vocab_size, cap)?;
                }

                if (self.fns.cu_memcpy_dtoh_async)(
                    lm.logits_out.as_mut_ptr() as *mut c_void,
                    d_logits,
                    std::mem::size_of_val(lm.logits_out),
                    stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemcpyDtoHAsync d_logits failed",
                    ));
                }
                if let Some(t0) = t_lm {
                    let _ = (self.fns.cu_stream_synchronize)(stream);
                    ws.resident.profile.lm_head_us = ws
                        .resident
                        .profile
                        .lm_head_us
                        .saturating_add(t0.elapsed().as_micros() as u64);
                }
            }

            let sync_rc = (self.fns.cu_stream_synchronize)(stream);
            if sync_rc != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuStreamSynchronize failed in gpu_finish_forward",
                ));
            }
        }

        Ok(())
    }

    /// Queues one dense Transformer layer across `M = slot_positions.len()` independent concurrent
    /// user sessions directly in GPU VRAM with **zero CPU↔GPU transfers and zero intermediate syncs**.
    ///
    /// Shares **one** padded `b8`/`b16` GEMM weight pass for QKV, Wo, Gate, Up, and Wdown across
    /// all `M` concurrent sessions while keeping each session's RoPE position and partitioned VRAM
    /// KV-cache slice (`slot_kv_bases[s]`) strictly isolated!
    pub fn gpu_forward_dense_layer_multi_slot(
        &self,
        p: &GpuDenseLayerParams<'_>,
        slot_kv_bases: &[usize],
        slot_positions: &[usize],
    ) -> Result<()> {
        let m = slot_positions.len();
        if m == 0 || slot_kv_bases.len() != m {
            return Err(ComputeError::InvalidConfig(
                "gpu_forward_dense_layer_multi_slot invalid slot counts",
            ));
        }
        let h = p.hidden_dim;
        let q_dim = p.n_heads.saturating_mul(p.head_dim);
        let kv_dim = p.n_kv_heads.saturating_mul(p.head_dim);
        let ffn_dim = p.w_gate.n_rows;
        let alloc_b = if (2..8).contains(&m) { 8 } else { m };

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if p.layer_idx >= ws.resident.kv_n_layers
            || ws.resident.kv_k_layers[p.layer_idx] == 0
            || ws.resident.kv_v_layers[p.layer_idx] == 0
            || p.n_kv_heads != ws.resident.kv_n_kv_heads
            || p.head_dim != ws.resident.kv_head_dim
        {
            return Err(ComputeError::InvalidConfig(
                "gpu_forward_dense_layer_multi_slot KV mismatch",
            ));
        }
        for (&base, &pos) in slot_kv_bases.iter().zip(slot_positions.iter()) {
            if base.saturating_add(pos).saturating_add(1) > ws.resident.kv_max_seq_len {
                return Err(ComputeError::InvalidConfig(
                    "gpu_forward_dense_layer_multi_slot slot KV out of bounds",
                ));
            }
        }

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_forward_dense_layer_multi_slot",
                ));
            }
            let stream = ws.stream;
            let (
                d_hidden,
                d_normed,
                d_q,
                d_k,
                d_v,
                d_attn_out,
                d_proj_out,
                d_gate,
                d_up,
                kv_k_base,
                kv_v_base,
                kv_ks_base,
                kv_vs_base,
                kv_mode,
            ) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_hidden, &mut res.hidden_cap, alloc_b * h * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, alloc_b * h * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_q, &mut res.q_cap, alloc_b * q_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_k, &mut res.k_cap, alloc_b * kv_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_v, &mut res.v_cap, alloc_b * kv_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, alloc_b * q_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, alloc_b * h * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_gate, &mut res.gate_cap, alloc_b * ffn_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_up, &mut res.up_cap, alloc_b * ffn_dim * 4, 4096)?;
                let kv_mode = res.kv_mode;
                let kv_ks = if kv_mode.is_quantized() { res.kv_k_scales[p.layer_idx] } else { 0 };
                let kv_vs = if kv_mode.is_quantized() { res.kv_v_scales[p.layer_idx] } else { 0 };
                (
                    res.d_hidden,
                    res.d_normed,
                    res.d_q,
                    res.d_k,
                    res.d_v,
                    res.d_attn_out,
                    res.d_proj_out,
                    res.d_gate,
                    res.d_up,
                    res.kv_k_layers[p.layer_idx],
                    res.kv_v_layers[p.layer_idx],
                    kv_ks,
                    kv_vs,
                    kv_mode,
                )
            };

            let d_attn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.attn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, m, h, p.eps)?;

            let d_wq = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wq)?;
            self.launch_device_matmul_multi_slot(stream, d_wq, p.wq.ggml_type, d_normed, d_q, q_dim, h, m)?;
            let d_wk = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wk)?;
            self.launch_device_matmul_multi_slot(stream, d_wk, p.wk.ggml_type, d_normed, d_k, kv_dim, h, m)?;
            let d_wv = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wv)?;
            self.launch_device_matmul_multi_slot(stream, d_wv, p.wv.ggml_type, d_normed, d_v, kv_dim, h, m)?;

            if let Some(bq) = p.bq {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bq)?;
                self.launch_add_bias(stream, d_q, ptr, m * q_dim, q_dim)?;
            }
            if let Some(bk) = p.bk {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bk)?;
                self.launch_add_bias(stream, d_k, ptr, m * kv_dim, kv_dim)?;
            }
            if let Some(bv) = p.bv {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bv)?;
                self.launch_add_bias(stream, d_v, ptr, m * kv_dim, kv_dim)?;
            }
            if let Some(qn) = p.q_norm {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, qn)?;
                self.launch_qk_norm(stream, d_q, ptr, qn.len, m, p.n_heads, p.head_dim, p.eps)?;
            }
            if let Some(kn) = p.k_norm {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, kn)?;
                self.launch_qk_norm(stream, d_k, ptr, kn.len, m, p.n_kv_heads, p.head_dim, p.eps)?;
            }

            let active_dim = p.rope_dim.clamp(2, p.head_dim) & !1;
            let half_rope = active_dim / 2;
            let inv_freq_scale = if p.freq_scale > 0.0 { 1.0 / p.freq_scale } else { 1.0 };
            let inv_dim_log2_base = (-2.0 / active_dim as f32) * p.freq_base.log2();
            let is_neox: u32 = if p.is_neox { 1 } else { 0 };
            for (s, (&kv_base, &pos)) in slot_kv_bases.iter().zip(slot_positions.iter()).enumerate() {
                let d_q_s = d_q + (s * q_dim * 4) as u64;
                let d_k_s = d_k + (s * kv_dim * 4) as u64;
                let d_v_s = d_v + (s * kv_dim * 4) as u64;
                let d_ao_s = d_attn_out + (s * q_dim * 4) as u64;
                self.launch_rope(stream, d_q_s, 1, p.n_heads, p.head_dim, half_rope, pos, inv_freq_scale, inv_dim_log2_base, is_neox)?;
                self.launch_rope(stream, d_k_s, 1, p.n_kv_heads, p.head_dim, half_rope, pos, inv_freq_scale, inv_dim_log2_base, is_neox)?;

                let data_off = (kv_base * kv_mode.data_bytes_per_pos(kv_dim)) as u64;
                let scale_off = (kv_base * kv_mode.scale_bytes_per_pos(kv_dim)) as u64;
                let kv_k = kv_k_base + data_off;
                let kv_v = kv_v_base + data_off;
                let kv_ks = if kv_mode.is_quantized() { kv_ks_base + scale_off } else { 0 };
                let kv_vs = if kv_mode.is_quantized() { kv_vs_base + scale_off } else { 0 };
                self.launch_kv_append_batch_mode(
                    stream, kv_mode, kv_k, kv_ks, kv_v, kv_vs, d_k_s, d_v_s, kv_dim, pos, 1,
                )?;
                self.launch_flash_attn_batch_mode(
                    stream, kv_mode, d_q_s, kv_k, kv_ks, kv_v, kv_vs, d_ao_s, p.n_heads,
                    p.n_kv_heads, p.head_dim, pos, 1,
                )?;
            }

            let d_bo = match p.bo {
                Some(bo) => Some(Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bo)?),
                None => None,
            };
            let d_ffn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ffn_norm)?;
            let d_wo = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wo)?;
            self.launch_device_matmul_multi_slot(stream, d_wo, p.wo.ggml_type, d_attn_out, d_proj_out, h, q_dim, m)?;
            if let Some(bo_ptr) = d_bo {
                self.launch_add_bias(stream, d_proj_out, bo_ptr, m * h, h)?;
            }
            self.launch_add_inplace(stream, d_hidden, d_proj_out, m * h)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, m, h, p.eps)?;

            let d_wgate = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_gate)?;
            self.launch_device_matmul_multi_slot(stream, d_wgate, p.w_gate.ggml_type, d_normed, d_gate, ffn_dim, h, m)?;
            let d_wup = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_up)?;
            self.launch_device_matmul_multi_slot(stream, d_wup, p.w_up.ggml_type, d_normed, d_up, ffn_dim, h, m)?;
            {
                let mut a_g = d_gate;
                let mut a_u = d_up;
                let mut a_n = (m * ffn_dim) as u32;
                let mut params: [*mut c_void; 3] = [
                    (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_n as *mut u32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_swiglu_inplace_f32,
                    ((m * ffn_dim) as u32).div_ceil(256).max(1),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA swiglu failed in multi_slot",
                    ));
                }
            }
            let d_wdown = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_down)?;
            self.launch_device_matmul_multi_slot(stream, d_wdown, p.w_down.ggml_type, d_gate, d_proj_out, h, ffn_dim, m)?;
            self.launch_add_inplace(stream, d_hidden, d_proj_out, m * h)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_moe_topk_on_buf(
        &self,
        stream: CUstream,
        d_lg: CUdeviceptr,
        d_bias: CUdeviceptr,
        d_ids: CUdeviceptr,
        d_w: CUdeviceptr,
        batch_size: usize,
        n_experts: usize,
        top_k: usize,
        gating_mode: u32,
        normalize_weights: bool,
        weight_scale: f32,
    ) -> Result<()> {
        let mut a_lg = d_lg;
        let mut a_bias = d_bias;
        let mut a_ids = d_ids;
        let mut a_w = d_w;
        let mut a_ne = n_experts as u32;
        let mut a_tk = top_k.min(n_experts) as u32;
        let mut a_gm = gating_mode;
        let mut a_nw = if normalize_weights { 1u32 } else { 0u32 };
        let mut a_ws = weight_scale;
        let mut params: [*mut c_void; 9] = [
            (&mut a_lg as *mut CUdeviceptr) as *mut c_void,
            (&mut a_bias as *mut CUdeviceptr) as *mut c_void,
            (&mut a_ids as *mut CUdeviceptr) as *mut c_void,
            (&mut a_w as *mut CUdeviceptr) as *mut c_void,
            (&mut a_ne as *mut u32) as *mut c_void,
            (&mut a_tk as *mut u32) as *mut c_void,
            (&mut a_gm as *mut u32) as *mut c_void,
            (&mut a_nw as *mut u32) as *mut c_void,
            (&mut a_ws as *mut f32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_moe_topk_route_f32,
                batch_size as u32,
                1,
                1,
                32,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel cipanion_moe_topk_route_f32 failed",
                ));
            }
        }
        Ok(())
    }

    /// Executes Softmax/Sigmoid + optional bias + Top-K selection + weight normalization directly
    /// on GPU (`n_experts <= 256`, `top_k <= 32`) via `cipanion_moe_topk_route_f32`.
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
        if batch_size == 0 || n_experts == 0 || top_k == 0 || n_experts > 256 || top_k > 32 {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_route_moe_topk dimensions out of range",
            ));
        }
        if router_logits.len() < batch_size * n_experts
            || exp_probs_bias.is_some_and(|b| b.len() < n_experts)
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_route_moe_topk slice too short",
            ));
        }
        let mut out_ids = vec![0u32; batch_size * top_k];
        let mut out_weights = vec![0.0f32; batch_size * top_k];
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_route_moe_topk",
                ));
            }
            let stream = ws.stream;
            let (d_lg, d_bias, d_ids, d_w) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_router, &mut res.moe_router_cap, batch_size * n_experts * 4, 1024)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_topk_ids, &mut res.moe_topk_ids_cap, batch_size * top_k * 4, 256)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_topk_weights, &mut res.moe_topk_weights_cap, batch_size * top_k * 4, 256)?;
                let d_bias = if exp_probs_bias.is_some() {
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_bias_tmp, &mut res.moe_bias_tmp_cap, n_experts * 4, 256)?;
                    res.d_moe_bias_tmp
                } else {
                    0
                };
                (res.d_moe_router, d_bias, res.d_moe_topk_ids, res.d_moe_topk_weights)
            };
            if (self.fns.cu_memcpy_htod_async)(d_lg, router_logits.as_ptr() as *const c_void, batch_size * n_experts * 4, stream) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("CUDA HtoD router_logits failed in gpu_route_moe_topk"));
            }
            if let Some(bias) = exp_probs_bias
                && (self.fns.cu_memcpy_htod_async)(d_bias, bias.as_ptr() as *const c_void, n_experts * 4, stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA HtoD bias failed in gpu_route_moe_topk"));
            }
            self.launch_moe_topk_on_buf(
                stream,
                d_lg,
                d_bias,
                d_ids,
                d_w,
                batch_size,
                n_experts,
                top_k,
                gating_mode,
                normalize_weights,
                weight_scale,
            )?;
            if (self.fns.cu_memcpy_dtoh_async)(out_ids.as_mut_ptr() as *mut c_void, d_ids, batch_size * top_k * 4, stream) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_dtoh_async)(out_weights.as_mut_ptr() as *mut c_void, d_w, batch_size * top_k * 4, stream) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA DtoH sync failed in gpu_route_moe_topk"));
            }
        }
        Ok((out_ids, out_weights))
    }

    /// Zeroes all GPU-resident Gated DeltaNet recurrent buffers (`conv_hist` + `ssm_state`)
    /// so a new conversation turn or sequence reset starts cleanly without CPU allocation.
    pub fn gpu_clear_recurrent_state(&self) {
        let Ok(ws) = self.workspace.lock() else {
            return;
        };
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return;
            }
            let stream = ws.stream;
            for (&_layer, &(ptr, cap_bytes)) in &ws.resident.deltanet_conv_hist {
                if ptr != 0 && cap_bytes >= 4 {
                    let _ = self.launch_zero_f32(stream, ptr, cap_bytes / 4);
                }
            }
            for (&_layer, &(ptr, cap_bytes)) in &ws.resident.deltanet_ssm_state {
                if ptr != 0 && cap_bytes >= 4 {
                    let _ = self.launch_zero_f32(stream, ptr, cap_bytes / 4);
                }
            }
        }
    }

    /// Executes a complete Gated DeltaNet hybrid linear-attention + dense SwiGLU FFN layer
    /// directly inside GPU VRAM across `[0..batch_size]` tokens with zero CPU↔GPU ping-pong.
    pub fn gpu_forward_deltanet_layer(&self, p: &GpuDeltaNetLayerParams<'_>) -> Result<()> {
        let b = p.batch_size;
        if b == 0 {
            return Ok(());
        }
        let h = p.hidden_dim;
        let hd = p.head_dim;
        let nk = p.n_k_heads;
        let nv = p.n_v_heads;
        let d_conv = p.d_conv;
        let key_dim = nk.saturating_mul(hd);
        let value_dim = nv.saturating_mul(hd);
        let conv_dim = key_dim.saturating_mul(2).saturating_add(value_dim);
        let ffn_dim = p.w_gate.n_rows;

        if h == 0
            || hd == 0
            || hd > 256
            || nk == 0
            || nv == 0
            || d_conv == 0
            || ffn_dim == 0
            || p.ssm_out.n_rows != h
            || p.ssm_out.n_cols != value_dim
            || p.w_gate.n_cols != h
            || p.w_up.n_rows != ffn_dim
            || p.w_up.n_cols != h
            || p.w_down.n_rows != h
            || p.w_down.n_cols != ffn_dim
            || p.dt_bias.len < nv
            || p.ssm_a.len < nv
            || p.conv_weight.len < conv_dim.saturating_mul(d_conv)
            || p.conv_bias.is_some_and(|cb| cb.len < conv_dim)
            || p.ssm_norm.is_some_and(|sn| sn.len != hd)
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_deltanet_layer invalid dimensions",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_forward_deltanet_layer",
                ));
            }
            let stream = ws.stream;

            if ws.resident.d_hidden == 0 || ws.resident.hidden_cap < b * h * 4 {
                return Err(ComputeError::InvalidConfig(
                    "CudaAccelerator::gpu_forward_deltanet_layer missing d_hidden (call gpu_begin_forward)",
                ));
            }

            let conv_hist_elems = conv_dim.saturating_mul(d_conv.saturating_sub(1)).max(1);
            let conv_hist_bytes = conv_hist_elems * 4;
            let ssm_state_elems = nv.saturating_mul(hd).saturating_mul(hd).max(1);
            let ssm_state_bytes = ssm_state_elems * 4;

            if ws.resident.capturing_full_graph {
                if ws.resident.full_graph_capture_aborted {
                    return Ok(());
                }
                let tmp_elems = conv_dim.saturating_add(value_dim).max(nv.saturating_mul(2));
                let max_dp4a_k = h.max(value_dim).max(ffn_dim);
                let q8_bytes = max_dp4a_k.div_ceil(32).saturating_mul(36).max(36);
                let conv_hist_entry = ws.resident.deltanet_conv_hist.get(&p.layer_idx).copied();
                let ssm_state_entry = ws.resident.deltanet_ssm_state.get(&p.layer_idx).copied();
                let bufs_ok = b == 1
                    && conv_hist_entry.is_some_and(|(ptr, cap)| ptr != 0 && cap >= conv_hist_bytes)
                    && ssm_state_entry.is_some_and(|(ptr, cap)| ptr != 0 && cap >= ssm_state_bytes)
                    && ws.resident.normed_cap >= h * 4
                    && ws.resident.attn_out_cap >= value_dim * 4
                    && ws.resident.proj_out_cap >= h * 4
                    && ws.resident.gate_cap >= ffn_dim * 4
                    && ws.resident.up_cap >= ffn_dim * 4
                    && ws.resident.dn_qkv_cap >= conv_dim * 4
                    && ws.resident.dn_z_cap >= value_dim * 4
                    && ws.resident.dn_beta_cap >= nv * 4
                    && ws.resident.dn_alpha_cap >= nv * 4
                    && ws.resident.dn_conv_out_cap >= conv_dim * 4
                    && ws.resident.dn_tmp_cap >= tmp_elems * 4;
                if !bufs_ok {
                    ws.resident.full_graph_capture_aborted = true;
                    ws.resident.full_graph_disabled = true;
                    return Ok(());
                }
                let d_conv_hist = conv_hist_entry.unwrap().0;
                let d_ssm_state = ssm_state_entry.unwrap().0;
                let d_hidden = ws.resident.d_hidden;
                let d_normed = ws.resident.d_normed;
                let d_attn_out = ws.resident.d_attn_out;
                let d_proj_out = ws.resident.d_proj_out;
                let d_gate = ws.resident.d_gate;
                let d_up = ws.resident.d_up;
                let d_dn_qkv = ws.resident.d_dn_qkv;
                let d_dn_z = ws.resident.d_dn_z;
                let d_dn_beta = ws.resident.d_dn_beta;
                let d_dn_alpha = ws.resident.d_dn_alpha;
                let d_dn_conv_out = ws.resident.d_dn_conv_out;
                let d_dn_tmp = ws.resident.d_dn_tmp;
                let d_x_q8 = (ws.resident.d_x_q8_1 != 0 && ws.resident.x_q8_1_cap >= q8_bytes)
                    .then_some(ws.resident.d_x_q8_1);

                let (
                    Some(d_attn_norm),
                    Some(d_wqkv_or_fused),
                    Some(d_wbeta_or_fused),
                    Some(d_dt_bias),
                    Some(d_ssm_a),
                    Some(d_conv_w),
                    Some(d_ssm_out),
                    Some(d_ffn_norm),
                    Some(d_wgate),
                    Some(d_wup),
                    Some(d_wdown),
                ) = (
                    Self::lookup_cached_f32_vec_only(&mut ws, p.attn_norm),
                    Self::lookup_cached_weight_only(&mut ws, p.wqkv_or_fused),
                    Self::lookup_cached_weight_only(&mut ws, p.w_beta_or_fused),
                    Self::lookup_cached_f32_vec_only(&mut ws, p.dt_bias),
                    Self::lookup_cached_f32_vec_only(&mut ws, p.ssm_a),
                    Self::lookup_cached_f32_vec_only(&mut ws, p.conv_weight),
                    Self::lookup_cached_weight_only(&mut ws, p.ssm_out),
                    Self::lookup_cached_f32_vec_only(&mut ws, p.ffn_norm),
                    Self::lookup_cached_weight_only(&mut ws, p.w_gate),
                    Self::lookup_cached_weight_only(&mut ws, p.w_up),
                    Self::lookup_cached_weight_only(&mut ws, p.w_down),
                ) else {
                    ws.resident.full_graph_capture_aborted = true;
                    ws.resident.full_graph_disabled = true;
                    return Ok(());
                };
                let d_wgz = if !p.has_fused_qkv_gate {
                    let Some(m) = p.w_gate_z else {
                        ws.resident.full_graph_capture_aborted = true;
                        ws.resident.full_graph_disabled = true;
                        return Ok(());
                    };
                    let Some(ptr) = Self::lookup_cached_weight_only(&mut ws, m) else {
                        ws.resident.full_graph_capture_aborted = true;
                        ws.resident.full_graph_disabled = true;
                        return Ok(());
                    };
                    Some(ptr)
                } else {
                    None
                };
                let d_wa = if !p.has_fused_beta_alpha {
                    let Some(m) = p.w_alpha else {
                        ws.resident.full_graph_capture_aborted = true;
                        ws.resident.full_graph_disabled = true;
                        return Ok(());
                    };
                    let Some(ptr) = Self::lookup_cached_weight_only(&mut ws, m) else {
                        ws.resident.full_graph_capture_aborted = true;
                        ws.resident.full_graph_disabled = true;
                        return Ok(());
                    };
                    Some(ptr)
                } else {
                    None
                };
                let (d_conv_b, has_conv_bias) = match p.conv_bias {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => (ptr, 1u32),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => (0u64, 0u32),
                };
                let (d_ssm_norm, has_head_norm) = match p.ssm_norm {
                    Some(v) => match Self::lookup_cached_f32_vec_only(&mut ws, v) {
                        Some(ptr) => (ptr, 1u32),
                        None => {
                            ws.resident.full_graph_capture_aborted = true;
                            ws.resident.full_graph_disabled = true;
                            return Ok(());
                        }
                    },
                    None => (0u64, 0u32),
                };

                self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, 1, h, p.eps)?;
                let qkv_dp4a = if let Some(xq8) = d_x_q8
                    && (Self::supports_dp4a_cols(p.wqkv_or_fused.ggml_type, h)
                        || Self::supports_dp4a_cols(p.w_beta_or_fused.ggml_type, h))
                {
                    self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                    Some(xq8)
                } else {
                    None
                };
                if p.has_fused_qkv_gate {
                    let src_rows = conv_dim + value_dim;
                    self.launch_device_matmul_ex(stream, d_wqkv_or_fused, p.wqkv_or_fused.ggml_type, d_normed, d_dn_tmp, src_rows, h, 1, None, false, qkv_dp4a)?;
                    self.launch_split_2d_rows(stream, d_dn_tmp, d_dn_qkv, d_dn_z, 1, src_rows, conv_dim, value_dim)?;
                } else {
                    self.launch_device_matmul_ex(stream, d_wqkv_or_fused, p.wqkv_or_fused.ggml_type, d_normed, d_dn_qkv, conv_dim, h, 1, None, false, qkv_dp4a)?;
                    let wgz = p.w_gate_z.unwrap();
                    self.launch_device_matmul_ex(stream, d_wgz.unwrap(), wgz.ggml_type, d_normed, d_dn_z, value_dim, h, 1, None, false, qkv_dp4a)?;
                }
                if p.has_fused_beta_alpha {
                    let src_rows = nv * 2;
                    self.launch_device_matmul_ex(stream, d_wbeta_or_fused, p.w_beta_or_fused.ggml_type, d_normed, d_dn_tmp, src_rows, h, 1, None, false, qkv_dp4a)?;
                    self.launch_split_2d_rows(stream, d_dn_tmp, d_dn_beta, d_dn_alpha, 1, src_rows, nv, nv)?;
                } else {
                    self.launch_device_matmul_ex(stream, d_wbeta_or_fused, p.w_beta_or_fused.ggml_type, d_normed, d_dn_beta, nv, h, 1, None, false, qkv_dp4a)?;
                    let wa = p.w_alpha.unwrap();
                    self.launch_device_matmul_ex(stream, d_wa.unwrap(), wa.ggml_type, d_normed, d_dn_alpha, nv, h, 1, None, false, qkv_dp4a)?;
                }
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) = (d_dn_beta, d_dn_alpha, d_dt_bias, d_ssm_a, 1u32, nv as u32);
                    let mut params: [*mut c_void; 6] = [(&mut a1 as *mut CUdeviceptr) as _, (&mut a2 as *mut CUdeviceptr) as _, (&mut a3 as *mut CUdeviceptr) as _, (&mut a4 as *mut CUdeviceptr) as _, (&mut a5 as *mut u32) as _, (&mut a6 as *mut u32) as _];
                    if (self.fns.cu_launch_kernel)(self.fn_dn_beta_decay_f32, (nv as u32).div_ceil(256).max(1), 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA dn_beta_decay failed in graph capture"));
                    }
                }
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9) = (d_conv_hist, d_dn_qkv, d_conv_w, d_conv_b, d_dn_conv_out, conv_dim as u32, d_conv as u32, 1u32, has_conv_bias);
                    let mut params: [*mut c_void; 9] = [(&mut a1 as *mut CUdeviceptr) as _, (&mut a2 as *mut CUdeviceptr) as _, (&mut a3 as *mut CUdeviceptr) as _, (&mut a4 as *mut CUdeviceptr) as _, (&mut a5 as *mut CUdeviceptr) as _, (&mut a6 as *mut u32) as _, (&mut a7 as *mut u32) as _, (&mut a8 as *mut u32) as _, (&mut a9 as *mut u32) as _];
                    if (self.fns.cu_launch_kernel)(self.fn_dn_conv1d_silu_f32, (conv_dim as u32).div_ceil(256).max(1), 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA dn_conv1d_silu failed in graph capture"));
                    }
                }
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) = (d_dn_conv_out, 1u32, conv_dim as u32, nk as u32, hd as u32, p.eps);
                    let mut params: [*mut c_void; 6] = [(&mut a1 as *mut CUdeviceptr) as _, (&mut a2 as *mut u32) as _, (&mut a3 as *mut u32) as _, (&mut a4 as *mut u32) as _, (&mut a5 as *mut u32) as _, (&mut a6 as *mut f32) as _];
                    if (self.fns.cu_launch_kernel)(self.fn_dn_l2_norm_qk_f32, (nk * 2) as u32, 1, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA dn_l2_norm_qk failed in graph capture"));
                    }
                }
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9, mut a10, mut a11, mut a12) = (d_ssm_state, d_dn_conv_out, d_dn_alpha, d_dn_beta, d_attn_out, 1u32, conv_dim as u32, key_dim as u32, value_dim as u32, nk as u32, nv as u32, hd as u32);
                    let mut params: [*mut c_void; 12] = [(&mut a1 as *mut CUdeviceptr) as _, (&mut a2 as *mut CUdeviceptr) as _, (&mut a3 as *mut CUdeviceptr) as _, (&mut a4 as *mut CUdeviceptr) as _, (&mut a5 as *mut CUdeviceptr) as _, (&mut a6 as *mut u32) as _, (&mut a7 as *mut u32) as _, (&mut a8 as *mut u32) as _, (&mut a9 as *mut u32) as _, (&mut a10 as *mut u32) as _, (&mut a11 as *mut u32) as _, (&mut a12 as *mut u32) as _];
                    if (self.fns.cu_launch_kernel)(self.fn_dn_step_f32, nv as u32, hd as u32, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA dn_step failed in graph capture"));
                    }
                }
                {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (d_attn_out, d_dn_z, d_ssm_norm, 1u32, nv as u32, hd as u32, has_head_norm, p.eps);
                    let mut params: [*mut c_void; 8] = [(&mut a1 as *mut CUdeviceptr) as _, (&mut a2 as *mut CUdeviceptr) as _, (&mut a3 as *mut CUdeviceptr) as _, (&mut a4 as *mut u32) as _, (&mut a5 as *mut u32) as _, (&mut a6 as *mut u32) as _, (&mut a7 as *mut u32) as _, (&mut a8 as *mut f32) as _];
                    if (self.fns.cu_launch_kernel)(self.fn_dn_gated_rmsnorm_silu_f32, nv as u32, 1, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA dn_gated_rmsnorm_silu failed in graph capture"));
                    }
                }
                let out_dp4a = if let Some(xq8) = d_x_q8 && Self::supports_dp4a_cols(p.ssm_out.ggml_type, value_dim) {
                    self.launch_quantize_q8_1(stream, d_attn_out, xq8, value_dim)?;
                    Some(xq8)
                } else { None };
                self.launch_device_matmul_ex(stream, d_ssm_out, p.ssm_out.ggml_type, d_attn_out, d_proj_out, h, value_dim, 1, None, false, out_dp4a)?;
                self.launch_add_inplace(stream, d_hidden, d_proj_out, h)?;
                self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, 1, h, p.eps)?;
                let gu_dp4a = if let Some(xq8) = d_x_q8 && (Self::supports_dp4a_cols(p.w_gate.ggml_type, h) || Self::supports_dp4a_cols(p.w_up.ggml_type, h)) {
                    self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                    Some(xq8)
                } else { None };
                self.launch_device_matmul_ex(stream, d_wgate, p.w_gate.ggml_type, d_normed, d_gate, ffn_dim, h, 1, None, false, gu_dp4a)?;
                self.launch_device_matmul_ex(stream, d_wup, p.w_up.ggml_type, d_normed, d_up, ffn_dim, h, 1, None, false, gu_dp4a)?;
                {
                    let (mut a_g, mut a_u, mut a_n) = (d_gate, d_up, ffn_dim as u32);
                    let mut params: [*mut c_void; 3] = [(&mut a_g as *mut CUdeviceptr) as _, (&mut a_u as *mut CUdeviceptr) as _, (&mut a_n as *mut u32) as _];
                    if (self.fns.cu_launch_kernel)(self.fn_swiglu_inplace_f32, (ffn_dim as u32).div_ceil(256).max(1), 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA swiglu failed in deltanet graph capture"));
                    }
                }
                let down_dp4a = if let Some(xq8) = d_x_q8 && Self::supports_dp4a_cols(p.w_down.ggml_type, ffn_dim) {
                    self.launch_quantize_q8_1(stream, d_gate, xq8, ffn_dim)?;
                    Some(xq8)
                } else { None };
                self.launch_device_matmul_ex(stream, d_wdown, p.w_down.ggml_type, d_gate, d_proj_out, h, ffn_dim, 1, None, false, down_dp4a)?;
                self.launch_add_inplace(stream, d_hidden, d_proj_out, h)?;
                return Ok(());
            }

            let mut need_zero_conv = false;
            let d_conv_hist = {
                let entry = ws.resident.deltanet_conv_hist.get(&p.layer_idx).copied();
                match entry {
                    Some((ptr, cap)) if ptr != 0 && cap >= conv_hist_bytes => ptr,
                    Some((old_ptr, _)) => {
                        if old_ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(old_ptr);
                        }
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, conv_hist_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_conv_hist failed",
                            ));
                        }
                        ws.resident
                            .deltanet_conv_hist
                            .insert(p.layer_idx, (new_ptr, conv_hist_bytes));
                        need_zero_conv = true;
                        new_ptr
                    }
                    None => {
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, conv_hist_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_conv_hist failed",
                            ));
                        }
                        ws.resident
                            .deltanet_conv_hist
                            .insert(p.layer_idx, (new_ptr, conv_hist_bytes));
                        need_zero_conv = true;
                        new_ptr
                    }
                }
            };
            if need_zero_conv {
                self.launch_zero_f32(stream, d_conv_hist, conv_hist_elems)?;
            }

            let mut need_zero_ssm = false;
            let d_ssm_state = {
                let entry = ws.resident.deltanet_ssm_state.get(&p.layer_idx).copied();
                match entry {
                    Some((ptr, cap)) if ptr != 0 && cap >= ssm_state_bytes => ptr,
                    Some((old_ptr, _)) => {
                        if old_ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(old_ptr);
                        }
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, ssm_state_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_ssm_state failed",
                            ));
                        }
                        ws.resident
                            .deltanet_ssm_state
                            .insert(p.layer_idx, (new_ptr, ssm_state_bytes));
                        need_zero_ssm = true;
                        new_ptr
                    }
                    None => {
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, ssm_state_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_ssm_state failed",
                            ));
                        }
                        ws.resident
                            .deltanet_ssm_state
                            .insert(p.layer_idx, (new_ptr, ssm_state_bytes));
                        need_zero_ssm = true;
                        new_ptr
                    }
                }
            };
            if need_zero_ssm {
                self.launch_zero_f32(stream, d_ssm_state, ssm_state_elems)?;
            }

            let hidden_bytes = b * h * 4;
            let conv_bytes = b * conv_dim * 4;
            let val_bytes = b * value_dim * 4;
            let nv_bytes = b * nv * 4;
            let ffn_bytes = b * ffn_dim * 4;
            let tmp_elems = b * conv_dim.saturating_add(value_dim).max(nv.saturating_mul(2));
            let tmp_bytes = tmp_elems * 4;

            let (
                d_hidden,
                d_normed,
                d_attn_out,
                d_proj_out,
                d_gate,
                d_up,
                d_dn_qkv,
                d_dn_z,
                d_dn_beta,
                d_dn_alpha,
                d_dn_conv_out,
                d_dn_tmp,
                tc_bufs,
                d_x_q8,
            ) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, hidden_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, val_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, hidden_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_gate, &mut res.gate_cap, ffn_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_up, &mut res.up_cap, ffn_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_qkv, &mut res.dn_qkv_cap, conv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_z, &mut res.dn_z_cap, val_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_beta, &mut res.dn_beta_cap, nv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_alpha, &mut res.dn_alpha_cap, nv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_conv_out, &mut res.dn_conv_out_cap, conv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_tmp, &mut res.dn_tmp_cap, tmp_bytes, 4096)?;

                let max_k = h.max(conv_dim).max(value_dim).max(ffn_dim);
                let tc_bufs = self.prepare_tc_gemm_ctx(stream, res, b, max_k);
                let d_x_q8 = if b == 1 {
                    let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
                    if Self::ensure_device_buf(&self.fns, stream, &mut res.d_x_q8_1, &mut res.x_q8_1_cap, q8_bytes, 256).is_ok() {
                        Some(res.d_x_q8_1)
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    res.d_hidden,
                    res.d_normed,
                    res.d_attn_out,
                    res.d_proj_out,
                    res.d_gate,
                    res.d_up,
                    res.d_dn_qkv,
                    res.d_dn_z,
                    res.d_dn_beta,
                    res.d_dn_alpha,
                    res.d_dn_conv_out,
                    res.d_dn_tmp,
                    tc_bufs,
                    d_x_q8,
                )
            };

            // 1. Pre-Attention RMSNorm
            let d_attn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.attn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, b, h, p.eps)?;

            // 2. DeltaNet Input Projections (`qkv_mixed`, `z`, `beta`, `alpha`)
            let mut norm_q8_ready = false;
            let qkv_dp4a = if let Some(xq8) = d_x_q8
                && (Self::supports_dp4a_cols(p.wqkv_or_fused.ggml_type, h)
                    || Self::supports_dp4a_cols(p.w_beta_or_fused.ggml_type, h))
            {
                self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                norm_q8_ready = true;
                Some(xq8)
            } else {
                None
            };
            let _ = norm_q8_ready;

            let mut reused_tc_x = if p.has_fused_qkv_gate {
                let src_rows = conv_dim + value_dim;
                let d_w = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wqkv_or_fused)?;
                let used = self.launch_device_matmul_ex(
                    stream, d_w, p.wqkv_or_fused.ggml_type, d_normed, d_dn_tmp, src_rows, h, b, tc_bufs, false, qkv_dp4a,
                )?;
                self.launch_split_2d_rows(
                    stream, d_dn_tmp, d_dn_qkv, d_dn_z, b, src_rows, conv_dim, value_dim,
                )?;
                used
            } else {
                let d_wqkv = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wqkv_or_fused)?;
                let used = self.launch_device_matmul_ex(
                    stream, d_wqkv, p.wqkv_or_fused.ggml_type, d_normed, d_dn_qkv, conv_dim, h, b, tc_bufs, false, qkv_dp4a,
                )?;
                let wgz = p.w_gate_z.ok_or(ComputeError::InvalidConfig(
                    "gpu_forward_deltanet_layer missing w_gate_z",
                ))?;
                let d_wgz = Self::resolve_device_weight_ptr(&self.fns, &mut ws, wgz)?;
                used | self.launch_device_matmul_ex(
                    stream, d_wgz, wgz.ggml_type, d_normed, d_dn_z, value_dim, h, b, tc_bufs, used, qkv_dp4a,
                )?
            };

            if p.has_fused_beta_alpha {
                let src_rows = nv * 2;
                let d_wba = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_beta_or_fused)?;
                let _ = self.launch_device_matmul_ex(
                    stream, d_wba, p.w_beta_or_fused.ggml_type, d_normed, d_dn_tmp, src_rows, h, b, tc_bufs, reused_tc_x, qkv_dp4a,
                )?;
                self.launch_split_2d_rows(
                    stream, d_dn_tmp, d_dn_beta, d_dn_alpha, b, src_rows, nv, nv,
                )?;
            } else {
                let d_wb = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_beta_or_fused)?;
                reused_tc_x |= self.launch_device_matmul_ex(
                    stream, d_wb, p.w_beta_or_fused.ggml_type, d_normed, d_dn_beta, nv, h, b, tc_bufs, reused_tc_x, qkv_dp4a,
                )?;
                let wa = p.w_alpha.ok_or(ComputeError::InvalidConfig(
                    "gpu_forward_deltanet_layer missing w_alpha",
                ))?;
                let d_wa = Self::resolve_device_weight_ptr(&self.fns, &mut ws, wa)?;
                let _ = self.launch_device_matmul_ex(
                    stream, d_wa, wa.ggml_type, d_normed, d_dn_alpha, nv, h, b, tc_bufs, reused_tc_x, qkv_dp4a,
                )?;
            }

            // 3. Beta sigmoid & Decay gate (`softplus(alpha + dt_bias) * ssm_a`)
            let d_dt_bias = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.dt_bias)?;
            let d_ssm_a = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ssm_a)?;
            {
                let mut a_beta = d_dn_beta;
                let mut a_alpha = d_dn_alpha;
                let mut a_dt = d_dt_bias;
                let mut a_sa = d_ssm_a;
                let mut a_b = b as u32;
                let mut a_nv = nv as u32;
                let mut params: [*mut c_void; 6] = [
                    (&mut a_beta as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_alpha as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_dt as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_sa as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_nv as *mut u32) as *mut c_void,
                ];
                let grid_x = ((b * nv) as u32).div_ceil(256).max(1);
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_beta_decay_f32,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel cipanion_deltanet_beta_decay_f32 failed",
                    ));
                }
            }

            // 4. Causal depthwise 1D convolution + SiLU across `[0..b]`
            let d_conv_w = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.conv_weight)?;
            let (d_conv_b, has_conv_bias) = if let Some(cb) = p.conv_bias {
                (Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, cb)?, 1u32)
            } else {
                (0u64, 0u32)
            };
            {
                let mut a_hist = d_conv_hist;
                let mut a_in = d_dn_qkv;
                let mut a_w = d_conv_w;
                let mut a_bias = d_conv_b;
                let mut a_out = d_dn_conv_out;
                let mut a_cdim = conv_dim as u32;
                let mut a_dc = d_conv as u32;
                let mut a_b = b as u32;
                let mut a_hb = has_conv_bias;
                let mut params: [*mut c_void; 9] = [
                    (&mut a_hist as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_in as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_w as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_bias as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_cdim as *mut u32) as *mut c_void,
                    (&mut a_dc as *mut u32) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_hb as *mut u32) as *mut c_void,
                ];
                let grid_x = (conv_dim as u32).div_ceil(256).max(1);
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_conv1d_silu_f32,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel cipanion_deltanet_conv1d_silu_f32 failed",
                    ));
                }
            }

            // 5. Per-head L2-Normalization on Q & K heads inside `d_dn_conv_out`
            {
                let mut a_co = d_dn_conv_out;
                let mut a_b = b as u32;
                let mut a_cdim = conv_dim as u32;
                let mut a_nk = nk as u32;
                let mut a_hd = hd as u32;
                let mut a_eps = p.eps;
                let mut params: [*mut c_void; 6] = [
                    (&mut a_co as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_cdim as *mut u32) as *mut c_void,
                    (&mut a_nk as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                    (&mut a_eps as *mut f32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_l2_norm_qk_f32,
                    (nk * 2) as u32,
                    b as u32,
                    1,
                    32,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel cipanion_deltanet_l2_norm_qk_f32 failed",
                    ));
                }
            }

            // 6. Gated DeltaNet Recurrent Step across `[0..b]`
            {
                let mut a_st = d_ssm_state;
                let mut a_co = d_dn_conv_out;
                let mut a_dec = d_dn_alpha;
                let mut a_beta = d_dn_beta;
                let mut a_out = d_attn_out;
                let mut a_b = b as u32;
                let mut a_cdim = conv_dim as u32;
                let mut a_kdim = key_dim as u32;
                let mut a_vdim = value_dim as u32;
                let mut a_nk = nk as u32;
                let mut a_nv = nv as u32;
                let mut a_hd = hd as u32;
                let mut params: [*mut c_void; 12] = [
                    (&mut a_st as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_co as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_dec as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_beta as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_cdim as *mut u32) as *mut c_void,
                    (&mut a_kdim as *mut u32) as *mut c_void,
                    (&mut a_vdim as *mut u32) as *mut c_void,
                    (&mut a_nk as *mut u32) as *mut c_void,
                    (&mut a_nv as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_step_f32,
                    nv as u32,
                    hd as u32,
                    1,
                    32,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel cipanion_gated_deltanet_step_f32 failed",
                    ));
                }
            }

            // 7. Gated RMSNorm * SiLU (`rms_norm(out, ssm_norm) * silu(z)`)
            let (d_ssm_norm, has_head_norm) = if let Some(sn) = p.ssm_norm {
                (Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, sn)?, 1u32)
            } else {
                (0u64, 0u32)
            };
            {
                let mut a_out = d_attn_out;
                let mut a_z = d_dn_z;
                let mut a_nw = d_ssm_norm;
                let mut a_b = b as u32;
                let mut a_nv = nv as u32;
                let mut a_hd = hd as u32;
                let mut a_hn = has_head_norm;
                let mut a_eps = p.eps;
                let mut params: [*mut c_void; 8] = [
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_z as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_nw as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_nv as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                    (&mut a_hn as *mut u32) as *mut c_void,
                    (&mut a_eps as *mut f32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_gated_rmsnorm_silu_f32,
                    nv as u32,
                    b as u32,
                    1,
                    32,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel cipanion_gated_rmsnorm_silu_f32 failed",
                    ));
                }
            }

            // 8. Output Projection (`ssm_out`) + Residual
            let d_ssm_out = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.ssm_out)?;
            let out_dp4a = if let Some(xq8) = d_x_q8
                && Self::supports_dp4a_cols(p.ssm_out.ggml_type, value_dim)
            {
                self.launch_quantize_q8_1(stream, d_attn_out, xq8, value_dim)?;
                Some(xq8)
            } else {
                None
            };
            self.launch_device_matmul_ex(
                stream, d_ssm_out, p.ssm_out.ggml_type, d_attn_out, d_proj_out, h, value_dim, b, tc_bufs, false, out_dp4a,
            )?;
            self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;

            // 9. Pre-FFN RMSNorm + SwiGLU FFN + Residual
            let d_ffn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ffn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, b, h, p.eps)?;

            let gu_dp4a = if let Some(xq8) = d_x_q8
                && (Self::supports_dp4a_cols(p.w_gate.ggml_type, h) || Self::supports_dp4a_cols(p.w_up.ggml_type, h))
            {
                self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                Some(xq8)
            } else {
                None
            };
            let d_wgate = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_gate)?;
            let gate_used_tc = self.launch_device_matmul_ex(
                stream, d_wgate, p.w_gate.ggml_type, d_normed, d_gate, ffn_dim, h, b, tc_bufs, false, gu_dp4a,
            )?;
            let d_wup = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_up)?;
            self.launch_device_matmul_ex(
                stream, d_wup, p.w_up.ggml_type, d_normed, d_up, ffn_dim, h, b, tc_bufs, gate_used_tc, gu_dp4a,
            )?;
            {
                let mut a_g = d_gate;
                let mut a_u = d_up;
                let mut a_n = (b * ffn_dim) as u32;
                let mut params: [*mut c_void; 3] = [
                    (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_n as *mut u32) as *mut c_void,
                ];
                let grid_x = ((b * ffn_dim) as u32).div_ceil(256).max(1);
                if (self.fns.cu_launch_kernel)(
                    self.fn_swiglu_inplace_f32,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel swiglu_inplace_f32 failed in deltanet",
                    ));
                }
            }
            let down_dp4a = if let Some(xq8) = d_x_q8
                && Self::supports_dp4a_cols(p.w_down.ggml_type, ffn_dim)
            {
                self.launch_quantize_q8_1(stream, d_gate, xq8, ffn_dim)?;
                Some(xq8)
            } else {
                None
            };
            let d_wdown = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_down)?;
            self.launch_device_matmul_ex(
                stream, d_wdown, p.w_down.ggml_type, d_gate, d_proj_out, h, ffn_dim, b, tc_bufs, false, down_dp4a,
            )?;
            self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;
        }

        Ok(())
    }

    /// Executes GPU-resident Attention + Pre-FFN RMSNorm + Router projection on VRAM `d_hidden`,
    /// returning `[batch_size, n_experts]` router logits while leaving normalized hidden states in `d_normed`.
    pub fn gpu_forward_moe_attn_and_router(
        &self,
        p: &GpuMoeAttnRouterParams<'_>,
        router_logits_out: &mut [f32],
    ) -> Result<()> {
        self.gpu_forward_moe_attn_and_router_ex(p, router_logits_out, None)
    }

    /// Extended MoE Attention + Router forward that also optionally evaluates `FfnGateInpShexp`
    /// (`sigmoid(dot(shexp_gate, normed))` per token) in the same single GPU synchronization.
    pub fn gpu_forward_moe_attn_and_router_ex(
        &self,
        p: &GpuMoeAttnRouterParams<'_>,
        router_logits_out: &mut [f32],
        shexp_scales_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let b = p.batch_size;
        if b == 0 {
            return Ok(());
        }
        let h = p.hidden_dim;
        let q_dim = p.n_heads.saturating_mul(p.head_dim);
        let kv_dim = p.n_kv_heads.saturating_mul(p.head_dim);
        let n_experts = p.w_router.n_rows;
        let expected_wq_rows = if p.has_q_gate {
            q_dim.saturating_mul(2)
        } else {
            q_dim
        };
        if h == 0
            || p.n_heads == 0
            || p.n_kv_heads == 0
            || p.head_dim == 0
            || p.head_dim > 256
            || (p.head_dim & 1) != 0
            || n_experts == 0
            || router_logits_out.len() < b * n_experts
            || p.wq.n_rows != expected_wq_rows
            || p.wq.n_cols != h
            || p.wk.n_rows != kv_dim
            || p.wk.n_cols != h
            || p.wv.n_rows != kv_dim
            || p.wv.n_cols != h
            || p.wo.n_rows != h
            || p.wo.n_cols != q_dim
            || p.w_router.n_cols != h
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_moe_attn_and_router invalid dimensions",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if p.layer_idx >= ws.resident.kv_n_layers
            || ws.resident.kv_k_layers[p.layer_idx] == 0
            || ws.resident.kv_v_layers[p.layer_idx] == 0
            || p.n_kv_heads != ws.resident.kv_n_kv_heads
            || p.head_dim != ws.resident.kv_head_dim
            || p.start_pos.saturating_add(b) > ws.resident.kv_max_seq_len
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_moe_attn_and_router KV-cache not initialized or out of bounds",
            ));
        }

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_forward_moe_attn_and_router",
                ));
            }
            let stream = ws.stream;
            if ws.resident.d_hidden == 0 || ws.resident.hidden_cap < b * h * 4 {
                return Err(ComputeError::InvalidConfig(
                    "CudaAccelerator::gpu_forward_moe_attn_and_router missing d_hidden",
                ));
            }
            let hidden_bytes = b * h * 4;
            let q_bytes = b * q_dim * 4;
            let kv_bytes = b * kv_dim * 4;
            let router_bytes = b * n_experts * 4;

            let (
                d_hidden,
                d_normed,
                d_q,
                d_k,
                d_v,
                d_attn_out,
                d_proj_out,
                d_moe_router,
                kv_k,
                kv_v,
                kv_ks,
                kv_vs,
                kv_mode,
                tc_bufs,
                d_x_q8,
            ) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, hidden_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_q, &mut res.q_cap, q_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_k, &mut res.k_cap, kv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_v, &mut res.v_cap, kv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, q_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, hidden_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_router, &mut res.moe_router_cap, router_bytes, 1024)?;
                if p.has_q_gate {
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_q_gate, &mut res.q_gate_cap, q_bytes.saturating_mul(2), 4096)?;
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_gate, &mut res.attn_gate_cap, q_bytes, 4096)?;
                }
                let kv_mode = res.kv_mode;
                let kv_ks = if kv_mode.is_quantized() { res.kv_k_scales[p.layer_idx] } else { 0 };
                let kv_vs = if kv_mode.is_quantized() { res.kv_v_scales[p.layer_idx] } else { 0 };
                let max_k = h.max(q_dim);
                let tc_bufs = self.prepare_tc_gemm_ctx(stream, res, b, max_k);
                let d_x_q8 = if b == 1 {
                    let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
                    if Self::ensure_device_buf(&self.fns, stream, &mut res.d_x_q8_1, &mut res.x_q8_1_cap, q8_bytes, 256).is_ok() {
                        Some(res.d_x_q8_1)
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    res.d_hidden,
                    res.d_normed,
                    res.d_q,
                    res.d_k,
                    res.d_v,
                    res.d_attn_out,
                    res.d_proj_out,
                    res.d_moe_router,
                    res.kv_k_layers[p.layer_idx],
                    res.kv_v_layers[p.layer_idx],
                    kv_ks,
                    kv_vs,
                    kv_mode,
                    tc_bufs,
                    d_x_q8,
                )
            };

            let d_attn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.attn_norm)?;
            let qkv_dp4a = if self.prefer_dp4a()
                && let Some(xq8) = d_x_q8
                && (Self::supports_dp4a_cols(p.wq.ggml_type, h)
                    || Self::supports_dp4a_cols(p.wk.ggml_type, h)
                    || Self::supports_dp4a_cols(p.wv.ggml_type, h))
            {
                Some(xq8)
            } else {
                None
            };
            if b == 1
                && h % 32 == 0
                && let Some(xq8) = qkv_dp4a
            {
                self.launch_rmsnorm_q8_1(stream, d_normed, d_hidden, d_attn_norm, xq8, h, p.eps)?;
            } else {
                self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, b, h, p.eps)?;
                if let Some(xq8) = qkv_dp4a {
                    self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                }
            }
            let d_q_dst = if p.has_q_gate { ws.resident.d_q_gate } else { d_q };
            let d_wq = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wq)?;
            let q_used_tc = self.launch_device_matmul_ex(
                stream, d_wq, p.wq.ggml_type, d_normed, d_q_dst, expected_wq_rows, h, b, tc_bufs, false, qkv_dp4a,
            )?;
            let d_wk = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wk)?;
            let k_used_tc = self.launch_device_matmul_ex(
                stream, d_wk, p.wk.ggml_type, d_normed, d_k, kv_dim, h, b, tc_bufs, q_used_tc, qkv_dp4a,
            )?;
            let d_wv = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wv)?;
            self.launch_device_matmul_ex(
                stream, d_wv, p.wv.ggml_type, d_normed, d_v, kv_dim, h, b, tc_bufs, q_used_tc || k_used_tc, qkv_dp4a,
            )?;

            if let Some(bq) = p.bq {
                let d_bq = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bq)?;
                self.launch_add_bias(stream, d_q_dst, d_bq, b * expected_wq_rows, expected_wq_rows)?;
            }
            if p.has_q_gate {
                let d_qg = ws.resident.d_q_gate;
                let d_ag = ws.resident.d_attn_gate;
                self.launch_split_q_gate(stream, d_qg, d_q, d_ag, b, p.n_heads, p.head_dim)?;
            }
            if let Some(bk) = p.bk {
                let d_bk = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bk)?;
                self.launch_add_bias(stream, d_k, d_bk, b * kv_dim, kv_dim)?;
            }
            if let Some(bv) = p.bv {
                let d_bv = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bv)?;
                self.launch_add_bias(stream, d_v, d_bv, b * kv_dim, kv_dim)?;
            }
            if let Some(qn) = p.q_norm {
                let d_qn = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, qn)?;
                self.launch_qk_norm(stream, d_q, d_qn, qn.len, b, p.n_heads, p.head_dim, p.eps)?;
            }
            if let Some(kn) = p.k_norm {
                let d_kn = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, kn)?;
                self.launch_qk_norm(stream, d_k, d_kn, kn.len, b, p.n_kv_heads, p.head_dim, p.eps)?;
            }

            let active_dim = p.rope_dim.clamp(2, p.head_dim) & !1;
            let half_rope = active_dim / 2;
            let inv_freq_scale = if p.freq_scale > 0.0 { 1.0 / p.freq_scale } else { 1.0 };
            let inv_dim_log2_base = (-2.0 / active_dim as f32) * p.freq_base.log2();
            let is_neox: u32 = if p.is_neox { 1 } else { 0 };
            self.launch_rope(stream, d_q, b, p.n_heads, p.head_dim, half_rope, p.start_pos, inv_freq_scale, inv_dim_log2_base, is_neox)?;
            self.launch_rope(stream, d_k, b, p.n_kv_heads, p.head_dim, half_rope, p.start_pos, inv_freq_scale, inv_dim_log2_base, is_neox)?;

            self.launch_kv_append_batch_mode(
                stream, kv_mode, kv_k, kv_ks, kv_v, kv_vs, d_k, d_v, kv_dim, p.start_pos, b,
            )?;

            let mut ran_vec_decode_fa = false;
            if b == 1
                && p.head_dim <= 128
                && ((kv_mode.is_quantized() && p.head_dim % 32 == 0) || (!kv_mode.is_quantized() && p.head_dim % 4 == 0))
            {
                if ws.resident.d_pos == 0 {
                    let mut ptr: CUdeviceptr = 0;
                    if (self.fns.cu_mem_alloc)(&mut ptr, 16) == CUDA_SUCCESS {
                        ws.resident.d_pos = ptr;
                    }
                }
                if ws.resident.d_pos != 0 {
                    ws.resident.h_pos_staging = p.start_pos as u32;
                    let d_pos = ws.resident.d_pos;
                    if (self.fns.cu_memcpy_htod_async)(d_pos, (&ws.resident.h_pos_staging as *const u32) as *const c_void, std::mem::size_of::<u32>(), stream) != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA HtoD d_pos failed in MoE FA"));
                    }
                    let d_fa_part = {
                        let need = p.n_heads.saturating_mul(2080).max(4096);
                        let res = &mut ws.resident;
                        if Self::ensure_device_buf(&self.fns, stream, &mut res.d_fa_partial, &mut res.fa_partial_cap, need, 4096).is_ok() {
                            res.d_fa_partial
                        } else {
                            0
                        }
                    };
                    self.launch_flash_attn_decode_dpos(stream, kv_mode, d_q, kv_k, kv_ks, kv_v, kv_vs, d_attn_out, p.n_heads, p.n_kv_heads, p.head_dim, d_pos, d_fa_part)?;
                    ran_vec_decode_fa = true;
                }
            }
            if !ran_vec_decode_fa {
                self.launch_flash_attn_batch_mode(
                    stream, kv_mode, d_q, kv_k, kv_ks, kv_v, kv_vs, d_attn_out, p.n_heads,
                    p.n_kv_heads, p.head_dim, p.start_pos, b,
                )?;
            }

            if p.has_q_gate {
                let d_ag = ws.resident.d_attn_gate;
                self.launch_mul_sigmoid_inplace(stream, d_attn_out, d_ag, b * q_dim)?;
            }

            let d_wo = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wo)?;
            let wo_dp4a = if let Some(xq8) = d_x_q8
                && Self::supports_dp4a_cols(p.wo.ggml_type, q_dim)
            {
                self.launch_quantize_q8_1(stream, d_attn_out, xq8, q_dim)?;
                Some(xq8)
            } else {
                None
            };
            self.launch_device_matmul_ex(stream, d_wo, p.wo.ggml_type, d_attn_out, d_proj_out, h, q_dim, b, tc_bufs, false, wo_dp4a)?;
            if let Some(bo) = p.bo {
                let d_bo = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bo)?;
                self.launch_add_bias(stream, d_proj_out, d_bo, b * h, h)?;
            }
            self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;

            // Pre-FFN RMSNorm + Router Projection
            let d_ffn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ffn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, b, h, p.eps)?;
            let d_wrouter = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_router)?;
            self.launch_device_matmul_ex(stream, d_wrouter, p.w_router.ggml_type, d_normed, d_moe_router, n_experts, h, b, tc_bufs, false, None)?;
            if let Some(br) = p.b_router {
                let d_br = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, br)?;
                self.launch_add_bias(stream, d_moe_router, d_br, b * n_experts, n_experts)?;
            }

            let mut shexp_host = if p.shexp_gate.is_some() && shexp_scales_out.is_some() {
                Some(vec![0.0f32; b])
            } else {
                None
            };
            if let (Some(sg), Some(ref mut sh_host)) = (p.shexp_gate, shexp_host.as_mut()) {
                if sg.len < h {
                    return Err(ComputeError::InvalidConfig(
                        "shexp_gate length < hidden_dim in gpu_forward_moe_attn_and_router_ex",
                    ));
                }
                let d_shexp_buf = {
                    let res = &mut ws.resident;
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_shexp_dot,
                        &mut res.shexp_dot_cap,
                        b * 4,
                        256,
                    )?;
                    res.d_shexp_dot
                };
                let sg_mat = GpuMatrixRef {
                    bytes: sg.bytes,
                    ggml_type: sg.ggml_type,
                    n_rows: 1,
                    n_cols: h,
                };
                let d_sg_w = Self::resolve_device_weight_ptr(&self.fns, &mut ws, sg_mat)?;
                self.launch_device_matmul_ex(
                    stream,
                    d_sg_w,
                    sg_mat.ggml_type,
                    d_normed,
                    d_shexp_buf,
                    1,
                    h,
                    b,
                    None,
                    false,
                    None,
                )?;
                if (self.fns.cu_memcpy_dtoh_async)(
                    sh_host.as_mut_ptr() as *mut c_void,
                    d_shexp_buf,
                    b * 4,
                    stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA DtoH shexp_dot failed in gpu_forward_moe_attn_and_router_ex",
                    ));
                }
            }

            if (self.fns.cu_memcpy_dtoh_async)(
                router_logits_out.as_mut_ptr() as *mut c_void,
                d_moe_router,
                router_bytes,
                stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH sync router_logits failed in gpu_forward_moe_attn_and_router",
                ));
            }
            if let (Some(sh_host), Some(out_scales)) = (shexp_host, shexp_scales_out) {
                for (dst, &x) in out_scales.iter_mut().zip(sh_host.iter()) {
                    *dst = 1.0f32 / (1.0f32 + (-x).exp());
                }
            }
        }
        Ok(())
    }

    /// Executes GPU-resident Gated DeltaNet Attention + Pre-FFN RMSNorm + Router + optional
    /// `FfnGateInpShexp` scalar projection (`qwen35moe`), returning router logits with 1 sync.
    pub fn gpu_forward_deltanet_attn_and_router(
        &self,
        p: &GpuDeltaNetMoeRouterParams<'_>,
        router_logits_out: &mut [f32],
        shexp_scales_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let b = p.batch_size;
        if b == 0 {
            return Ok(());
        }
        let h = p.hidden_dim;
        let hd = p.head_dim;
        let nk = p.n_k_heads;
        let nv = p.n_v_heads;
        let d_conv = p.d_conv;
        let key_dim = nk.saturating_mul(hd);
        let value_dim = nv.saturating_mul(hd);
        let conv_dim = key_dim.saturating_mul(2).saturating_add(value_dim);
        let n_experts = p.w_router.n_rows;

        if h == 0
            || hd == 0
            || hd > 256
            || nk == 0
            || nv == 0
            || d_conv == 0
            || n_experts == 0
            || router_logits_out.len() < b * n_experts
            || p.ssm_out.n_rows != h
            || p.ssm_out.n_cols != value_dim
            || p.w_router.n_cols != h
            || p.dt_bias.len < nv
            || p.ssm_a.len < nv
            || p.conv_weight.len < conv_dim.saturating_mul(d_conv)
            || p.conv_bias.is_some_and(|cb| cb.len < conv_dim)
            || p.ssm_norm.is_some_and(|sn| sn.len != hd)
        {
            return Err(ComputeError::InvalidConfig(
                "CudaAccelerator::gpu_forward_deltanet_attn_and_router invalid dimensions",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_forward_deltanet_attn_and_router",
                ));
            }
            let stream = ws.stream;
            if ws.resident.d_hidden == 0 || ws.resident.hidden_cap < b * h * 4 {
                return Err(ComputeError::InvalidConfig(
                    "CudaAccelerator::gpu_forward_deltanet_attn_and_router missing d_hidden",
                ));
            }

            let conv_hist_elems = conv_dim.saturating_mul(d_conv.saturating_sub(1)).max(1);
            let conv_hist_bytes = conv_hist_elems * 4;
            let ssm_state_elems = nv.saturating_mul(hd).saturating_mul(hd).max(1);
            let ssm_state_bytes = ssm_state_elems * 4;

            let mut need_zero_conv = false;
            let d_conv_hist = {
                match ws.resident.deltanet_conv_hist.get(&p.layer_idx).copied() {
                    Some((ptr, cap)) if ptr != 0 && cap >= conv_hist_bytes => ptr,
                    Some((old_ptr, _)) => {
                        if old_ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(old_ptr);
                        }
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, conv_hist_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_conv_hist failed",
                            ));
                        }
                        ws.resident
                            .deltanet_conv_hist
                            .insert(p.layer_idx, (new_ptr, conv_hist_bytes));
                        need_zero_conv = true;
                        new_ptr
                    }
                    None => {
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, conv_hist_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_conv_hist failed",
                            ));
                        }
                        ws.resident
                            .deltanet_conv_hist
                            .insert(p.layer_idx, (new_ptr, conv_hist_bytes));
                        need_zero_conv = true;
                        new_ptr
                    }
                }
            };
            if need_zero_conv {
                self.launch_zero_f32(stream, d_conv_hist, conv_hist_elems)?;
            }

            let mut need_zero_ssm = false;
            let d_ssm_state = {
                match ws.resident.deltanet_ssm_state.get(&p.layer_idx).copied() {
                    Some((ptr, cap)) if ptr != 0 && cap >= ssm_state_bytes => ptr,
                    Some((old_ptr, _)) => {
                        if old_ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(old_ptr);
                        }
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, ssm_state_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_ssm_state failed",
                            ));
                        }
                        ws.resident
                            .deltanet_ssm_state
                            .insert(p.layer_idx, (new_ptr, ssm_state_bytes));
                        need_zero_ssm = true;
                        new_ptr
                    }
                    None => {
                        let mut new_ptr: CUdeviceptr = 0;
                        if (self.fns.cu_mem_alloc)(&mut new_ptr, ssm_state_bytes) != CUDA_SUCCESS
                            || new_ptr == 0
                        {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemAlloc deltanet_ssm_state failed",
                            ));
                        }
                        ws.resident
                            .deltanet_ssm_state
                            .insert(p.layer_idx, (new_ptr, ssm_state_bytes));
                        need_zero_ssm = true;
                        new_ptr
                    }
                }
            };
            if need_zero_ssm {
                self.launch_zero_f32(stream, d_ssm_state, ssm_state_elems)?;
            }

            let hidden_bytes = b * h * 4;
            let conv_bytes = b * conv_dim * 4;
            let val_bytes = b * value_dim * 4;
            let nv_bytes = b * nv * 4;
            let router_bytes = b * n_experts * 4;
            let tmp_elems = b * conv_dim.saturating_add(value_dim).max(nv.saturating_mul(2));
            let tmp_bytes = tmp_elems * 4;

            let (
                d_hidden,
                d_normed,
                d_attn_out,
                d_proj_out,
                d_moe_router,
                d_dn_qkv,
                d_dn_z,
                d_dn_beta,
                d_dn_alpha,
                d_dn_conv_out,
                d_dn_tmp,
                tc_bufs,
                d_x_q8,
            ) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, hidden_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, val_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, hidden_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_router, &mut res.moe_router_cap, router_bytes, 1024)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_qkv, &mut res.dn_qkv_cap, conv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_z, &mut res.dn_z_cap, val_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_beta, &mut res.dn_beta_cap, nv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_alpha, &mut res.dn_alpha_cap, nv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_conv_out, &mut res.dn_conv_out_cap, conv_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_dn_tmp, &mut res.dn_tmp_cap, tmp_bytes, 4096)?;

                let max_k = h.max(conv_dim).max(value_dim);
                let tc_bufs = self.prepare_tc_gemm_ctx(stream, res, b, max_k);
                let d_x_q8 = if b == 1 {
                    let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
                    if Self::ensure_device_buf(&self.fns, stream, &mut res.d_x_q8_1, &mut res.x_q8_1_cap, q8_bytes, 256).is_ok() {
                        Some(res.d_x_q8_1)
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    res.d_hidden,
                    res.d_normed,
                    res.d_attn_out,
                    res.d_proj_out,
                    res.d_moe_router,
                    res.d_dn_qkv,
                    res.d_dn_z,
                    res.d_dn_beta,
                    res.d_dn_alpha,
                    res.d_dn_conv_out,
                    res.d_dn_tmp,
                    tc_bufs,
                    d_x_q8,
                )
            };

            let d_attn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.attn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, b, h, p.eps)?;

            let qkv_dp4a = if let Some(xq8) = d_x_q8
                && (Self::supports_dp4a_cols(p.wqkv_or_fused.ggml_type, h)
                    || Self::supports_dp4a_cols(p.w_beta_or_fused.ggml_type, h))
            {
                self.launch_quantize_q8_1(stream, d_normed, xq8, h)?;
                Some(xq8)
            } else {
                None
            };

            let mut reused_tc_x = if p.has_fused_qkv_gate {
                let src_rows = conv_dim + value_dim;
                let d_w = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wqkv_or_fused)?;
                let used = self.launch_device_matmul_ex(
                    stream, d_w, p.wqkv_or_fused.ggml_type, d_normed, d_dn_tmp, src_rows, h, b, tc_bufs, false, qkv_dp4a,
                )?;
                self.launch_split_2d_rows(
                    stream, d_dn_tmp, d_dn_qkv, d_dn_z, b, src_rows, conv_dim, value_dim,
                )?;
                used
            } else {
                let d_wqkv = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wqkv_or_fused)?;
                let used = self.launch_device_matmul_ex(
                    stream, d_wqkv, p.wqkv_or_fused.ggml_type, d_normed, d_dn_qkv, conv_dim, h, b, tc_bufs, false, qkv_dp4a,
                )?;
                let wgz = p.w_gate_z.ok_or(ComputeError::InvalidConfig(
                    "gpu_forward_deltanet_attn_and_router missing w_gate_z",
                ))?;
                let d_wgz = Self::resolve_device_weight_ptr(&self.fns, &mut ws, wgz)?;
                used | self.launch_device_matmul_ex(
                    stream, d_wgz, wgz.ggml_type, d_normed, d_dn_z, value_dim, h, b, tc_bufs, used, qkv_dp4a,
                )?
            };

            if p.has_fused_beta_alpha {
                let src_rows = nv * 2;
                let d_wba = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_beta_or_fused)?;
                let _ = self.launch_device_matmul_ex(
                    stream, d_wba, p.w_beta_or_fused.ggml_type, d_normed, d_dn_tmp, src_rows, h, b, tc_bufs, reused_tc_x, qkv_dp4a,
                )?;
                self.launch_split_2d_rows(
                    stream, d_dn_tmp, d_dn_beta, d_dn_alpha, b, src_rows, nv, nv,
                )?;
            } else {
                let d_wb = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_beta_or_fused)?;
                reused_tc_x |= self.launch_device_matmul_ex(
                    stream, d_wb, p.w_beta_or_fused.ggml_type, d_normed, d_dn_beta, nv, h, b, tc_bufs, reused_tc_x, qkv_dp4a,
                )?;
                let wa = p.w_alpha.ok_or(ComputeError::InvalidConfig(
                    "gpu_forward_deltanet_attn_and_router missing w_alpha",
                ))?;
                let d_wa = Self::resolve_device_weight_ptr(&self.fns, &mut ws, wa)?;
                let _ = self.launch_device_matmul_ex(
                    stream, d_wa, wa.ggml_type, d_normed, d_dn_alpha, nv, h, b, tc_bufs, reused_tc_x, qkv_dp4a,
                )?;
            }

            let d_dt_bias = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.dt_bias)?;
            let d_ssm_a = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ssm_a)?;
            {
                let mut a_beta = d_dn_beta;
                let mut a_alpha = d_dn_alpha;
                let mut a_dt = d_dt_bias;
                let mut a_sa = d_ssm_a;
                let mut a_b = b as u32;
                let mut a_nv = nv as u32;
                let mut params: [*mut c_void; 6] = [
                    (&mut a_beta as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_alpha as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_dt as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_sa as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_nv as *mut u32) as *mut c_void,
                ];
                let grid_x = ((b * nv) as u32).div_ceil(256).max(1);
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_beta_decay_f32,
                    grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA deltanet_beta_decay failed in MoE"));
                }
            }

            let d_conv_w = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.conv_weight)?;
            let (d_conv_b, has_conv_bias) = if let Some(cb) = p.conv_bias {
                (Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, cb)?, 1u32)
            } else {
                (0u64, 0u32)
            };
            {
                let mut a_hist = d_conv_hist;
                let mut a_in = d_dn_qkv;
                let mut a_w = d_conv_w;
                let mut a_bias = d_conv_b;
                let mut a_out = d_dn_conv_out;
                let mut a_cdim = conv_dim as u32;
                let mut a_dc = d_conv as u32;
                let mut a_b = b as u32;
                let mut a_hb = has_conv_bias;
                let mut params: [*mut c_void; 9] = [
                    (&mut a_hist as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_in as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_w as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_bias as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_cdim as *mut u32) as *mut c_void,
                    (&mut a_dc as *mut u32) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_hb as *mut u32) as *mut c_void,
                ];
                let grid_x = (conv_dim as u32).div_ceil(256).max(1);
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_conv1d_silu_f32,
                    grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA deltanet_conv1d_silu failed in MoE"));
                }
            }

            {
                let mut a_co = d_dn_conv_out;
                let mut a_b = b as u32;
                let mut a_cdim = conv_dim as u32;
                let mut a_nk = nk as u32;
                let mut a_hd = hd as u32;
                let mut a_eps = p.eps;
                let mut params: [*mut c_void; 6] = [
                    (&mut a_co as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_cdim as *mut u32) as *mut c_void,
                    (&mut a_nk as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                    (&mut a_eps as *mut f32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_l2_norm_qk_f32,
                    (nk * 2) as u32, b as u32, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA deltanet_l2_norm_qk failed in MoE"));
                }
            }

            {
                let mut a_st = d_ssm_state;
                let mut a_co = d_dn_conv_out;
                let mut a_dec = d_dn_alpha;
                let mut a_beta = d_dn_beta;
                let mut a_out = d_attn_out;
                let mut a_b = b as u32;
                let mut a_cdim = conv_dim as u32;
                let mut a_kdim = key_dim as u32;
                let mut a_vdim = value_dim as u32;
                let mut a_nk = nk as u32;
                let mut a_nv = nv as u32;
                let mut a_hd = hd as u32;
                let mut params: [*mut c_void; 12] = [
                    (&mut a_st as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_co as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_dec as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_beta as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_cdim as *mut u32) as *mut c_void,
                    (&mut a_kdim as *mut u32) as *mut c_void,
                    (&mut a_vdim as *mut u32) as *mut c_void,
                    (&mut a_nk as *mut u32) as *mut c_void,
                    (&mut a_nv as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_step_f32,
                    nv as u32, hd as u32, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA gated_deltanet_step failed in MoE"));
                }
            }

            let (d_ssm_norm, has_head_norm) = if let Some(sn) = p.ssm_norm {
                (Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, sn)?, 1u32)
            } else {
                (0u64, 0u32)
            };
            {
                let mut a_out = d_attn_out;
                let mut a_z = d_dn_z;
                let mut a_nw = d_ssm_norm;
                let mut a_b = b as u32;
                let mut a_nv = nv as u32;
                let mut a_hd = hd as u32;
                let mut a_hn = has_head_norm;
                let mut a_eps = p.eps;
                let mut params: [*mut c_void; 8] = [
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_z as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_nw as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_b as *mut u32) as *mut c_void,
                    (&mut a_nv as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                    (&mut a_hn as *mut u32) as *mut c_void,
                    (&mut a_eps as *mut f32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_dn_gated_rmsnorm_silu_f32,
                    nv as u32, b as u32, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA gated_rmsnorm_silu failed in MoE"));
                }
            }

            let d_ssm_out = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.ssm_out)?;
            let out_dp4a = if let Some(xq8) = d_x_q8
                && Self::supports_dp4a_cols(p.ssm_out.ggml_type, value_dim)
            {
                self.launch_quantize_q8_1(stream, d_attn_out, xq8, value_dim)?;
                Some(xq8)
            } else {
                None
            };
            self.launch_device_matmul_ex(
                stream, d_ssm_out, p.ssm_out.ggml_type, d_attn_out, d_proj_out, h, value_dim, b, tc_bufs, false, out_dp4a,
            )?;
            self.launch_add_inplace(stream, d_hidden, d_proj_out, b * h)?;

            // Pre-FFN RMSNorm + Router + Optional Shared-Expert Gate Scalar
            let d_ffn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ffn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, b, h, p.eps)?;
            let d_wrouter = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_router)?;
            self.launch_device_matmul_ex(
                stream, d_wrouter, p.w_router.ggml_type, d_normed, d_moe_router, n_experts, h, b, tc_bufs, false, None,
            )?;
            if let Some(br) = p.b_router {
                let d_br = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, br)?;
                self.launch_add_bias(stream, d_moe_router, d_br, b * n_experts, n_experts)?;
            }

            let mut shexp_host = if p.shexp_gate.is_some() && shexp_scales_out.is_some() {
                Some(vec![0.0f32; b])
            } else {
                None
            };
            if let (Some(sg), Some(ref mut sh_host)) = (p.shexp_gate, shexp_host.as_mut()) {
                if sg.len < h {
                    return Err(ComputeError::InvalidConfig(
                        "shexp_gate length < hidden_dim in gpu_forward_deltanet_attn_and_router",
                    ));
                }
                let d_shexp_buf = {
                    let res = &mut ws.resident;
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_shexp_dot,
                        &mut res.shexp_dot_cap,
                        b * 4,
                        256,
                    )?;
                    res.d_shexp_dot
                };
                let sg_mat = GpuMatrixRef {
                    bytes: sg.bytes,
                    ggml_type: sg.ggml_type,
                    n_rows: 1,
                    n_cols: h,
                };
                let d_sg_w = Self::resolve_device_weight_ptr(&self.fns, &mut ws, sg_mat)?;
                self.launch_device_matmul_ex(
                    stream,
                    d_sg_w,
                    sg_mat.ggml_type,
                    d_normed,
                    d_shexp_buf,
                    1,
                    h,
                    b,
                    None,
                    false,
                    None,
                )?;
                if (self.fns.cu_memcpy_dtoh_async)(
                    sh_host.as_mut_ptr() as *mut c_void,
                    d_shexp_buf,
                    b * 4,
                    stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA DtoH shexp_dot failed in gpu_forward_deltanet_attn_and_router",
                    ));
                }
            }

            if (self.fns.cu_memcpy_dtoh_async)(
                router_logits_out.as_mut_ptr() as *mut c_void,
                d_moe_router,
                router_bytes,
                stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH sync router_logits failed in gpu_forward_deltanet_attn_and_router",
                ));
            }
            if let (Some(sh_host), Some(out_scales)) = (shexp_host, shexp_scales_out) {
                for (dst, &x) in out_scales.iter_mut().zip(sh_host.iter()) {
                    *dst = 1.0f32 / (1.0f32 + (-x).exp());
                }
            }
        }
        Ok(())
    }

    /// Initializes the GPU MoE accumulator buffer for Top-K experts (`d_moe_accum = 0`).
    /// When `host_normed_in` is `Some`, uploads `d_normed` onto GPU for hybrid fallback models;
    /// when `None`, reuses `d_normed` already computed by [`Self::gpu_forward_moe_attn_and_router`].
    pub fn gpu_begin_moe_ffn_resident(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        host_normed_in: Option<&[f32]>,
    ) -> Result<()> {
        if batch_size == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let needed_elems = batch_size * hidden_dim;
        let needed_bytes = needed_elems * 4;
        if let Some(inp) = host_normed_in
            && inp.len() < needed_elems
        {
            return Err(ComputeError::InvalidConfig(
                "gpu_begin_moe_ffn_resident host_normed_in too short",
            ));
        }

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_begin_moe_ffn_resident",
                ));
            }
            let stream = ws.stream;
            let (d_accum, d_normed) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_accum, &mut res.moe_accum_cap, needed_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, needed_bytes, 4096)?;
                if host_normed_in.is_some() {
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, needed_bytes, 4096)?;
                } else if res.d_normed == 0 || res.normed_cap < needed_bytes {
                    return Err(ComputeError::InvalidConfig(
                        "gpu_begin_moe_ffn_resident missing d_normed",
                    ));
                }
                (res.d_moe_accum, res.d_normed)
            };
            if let Some(inp) = host_normed_in
                && (self.fns.cu_memcpy_htod_async)(
                    d_normed,
                    inp.as_ptr() as *const c_void,
                    needed_bytes,
                    stream,
                ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA HtoD normed failed in gpu_begin_moe_ffn_resident",
                ));
            }
            self.launch_zero_f32(stream, d_accum, needed_elems)?;
        }
        Ok(())
    }

    /// Executes one active SwiGLU expert on GPU (`gate + up -> swiglu -> down -> weighted accum`)
    /// directly on `stream` with zero synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_accumulate_moe_expert_resident(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        w_gate: GpuMatrixRef<'_>,
        w_up: GpuMatrixRef<'_>,
        w_down: GpuMatrixRef<'_>,
        token_indices: Option<&[u32]>,
        weights: &[f32],
    ) -> Result<()> {
        if batch_size == 0 || hidden_dim == 0 || weights.is_empty() {
            return Ok(());
        }
        let ffn_dim = w_gate.n_rows;
        if ffn_dim == 0
            || w_gate.n_cols != hidden_dim
            || w_up.n_rows != ffn_dim
            || w_up.n_cols != hidden_dim
            || w_down.n_rows != hidden_dim
            || w_down.n_cols != ffn_dim
        {
            return Err(ComputeError::InvalidConfig(
                "gpu_accumulate_moe_expert_resident weight dimension mismatch",
            ));
        }

        let k_tok = match token_indices {
            Some(ids) => {
                if ids.is_empty() || ids.len() != weights.len() {
                    return Err(ComputeError::InvalidConfig(
                        "gpu_accumulate_moe_expert_resident mismatched token_indices/weights",
                    ));
                }
                ids.len()
            }
            None => 1usize,
        };

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_accumulate_moe_expert_resident",
                ));
            }
            let d_wgate = Self::resolve_device_weight_ptr(&self.fns, &mut ws, w_gate)?;
            let d_wup = Self::resolve_device_weight_ptr(&self.fns, &mut ws, w_up)?;
            let d_wdown = Self::resolve_device_weight_ptr(&self.fns, &mut ws, w_down)?;
            self.execute_moe_expert_device_ptrs(
                &mut ws,
                hidden_dim,
                ffn_dim,
                k_tok,
                (d_wgate, w_gate.ggml_type),
                (d_wup, w_up.ggml_type),
                (d_wdown, w_down.ggml_type),
                token_indices,
                weights,
            )
        }
    }

    /// Attempts O(1) zero-hash execution of a pre-pinned `VramHot` MoE expert (`PackedMoeVramSlab`)
    /// directly from persistent CUDA VRAM pointers. Returns `Ok(true)` if executed, `Ok(false)` if not pinned.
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
        if batch_size == 0 || hidden_dim == 0 || weights.is_empty() {
            return Ok(false);
        }
        let k_tok = match token_indices {
            Some(ids) => {
                if ids.is_empty() || ids.len() != weights.len() {
                    return Err(ComputeError::InvalidConfig(
                        "gpu_try_accumulate_packed_moe_expert_resident mismatched token_indices/weights",
                    ));
                }
                ids.len()
            }
            None => 1usize,
        };
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(slab) = ws.packed_moe_slabs.get(&(layer_idx, expert_id)) else {
            return Ok(false);
        };
        let (Some((d_wgate, gt, ffn_dim)), Some((d_wup, ut, u_rows)), Some((d_wdown, dt, d_rows))) =
            (slab.gate, slab.up, slab.down)
        else {
            return Ok(false);
        };
        if ffn_dim == 0 || u_rows != ffn_dim || d_rows != hidden_dim {
            return Err(ComputeError::InvalidConfig(
                "packed_moe_slabs expert dimension mismatch",
            ));
        }
        ws.packed_moe_direct_hits = ws.packed_moe_direct_hits.saturating_add(1);
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_try_accumulate_packed_moe_expert_resident",
                ));
            }
            self.execute_moe_expert_device_ptrs(
                &mut ws,
                hidden_dim,
                ffn_dim,
                k_tok,
                (d_wgate, gt),
                (d_wup, ut),
                (d_wdown, dt),
                token_indices,
                weights,
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn execute_moe_expert_device_ptrs(
        &self,
        ws: &mut DeviceWorkspace,
        hidden_dim: usize,
        ffn_dim: usize,
        k_tok: usize,
        gate: (CUdeviceptr, GgmlType),
        up: (CUdeviceptr, GgmlType),
        down: (CUdeviceptr, GgmlType),
        token_indices: Option<&[u32]>,
        weights: &[f32],
    ) -> Result<()> {
        let stream = ws.stream;
        let in_bytes = k_tok * hidden_dim * 4;
        let ffn_bytes = k_tok * ffn_dim * 4;
        let (
            d_normed,
            d_moe_accum,
            d_moe_in,
            d_moe_tok_ids,
            d_moe_weights,
            d_gate,
            d_up,
            d_proj_out,
            tc_bufs,
            d_x_q8,
        ) = {
            let res = &mut ws.resident;
            if res.d_normed == 0 || res.d_moe_accum == 0 {
                return Err(ComputeError::InvalidConfig(
                    "gpu_accumulate_moe_expert_resident missing initialized d_normed/d_moe_accum",
                ));
            }
            unsafe {
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_gate, &mut res.gate_cap, ffn_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_up, &mut res.up_cap, ffn_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, in_bytes, 4096)?;
                if token_indices.is_some() {
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_in, &mut res.moe_in_cap, in_bytes, 4096)?;
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_tok_ids, &mut res.moe_tok_ids_cap, k_tok * 4, 256)?;
                    Self::ensure_device_buf(&self.fns, stream, &mut res.d_moe_weights, &mut res.moe_weights_cap, k_tok * 4, 256)?;
                }
            }
            let max_k = hidden_dim.max(ffn_dim);
            let tc_bufs = self.prepare_tc_gemm_ctx(stream, res, k_tok, max_k);
            let d_x_q8 = if k_tok == 1 {
                let q8_bytes = max_k.div_ceil(32).saturating_mul(36).max(36);
                if unsafe { Self::ensure_device_buf(&self.fns, stream, &mut res.d_x_q8_1, &mut res.x_q8_1_cap, q8_bytes, 256) }.is_ok() {
                    Some(res.d_x_q8_1)
                } else {
                    None
                }
            } else {
                None
            };
            (
                res.d_normed,
                res.d_moe_accum,
                res.d_moe_in,
                res.d_moe_tok_ids,
                res.d_moe_weights,
                res.d_gate,
                res.d_up,
                res.d_proj_out,
                tc_bufs,
                d_x_q8,
            )
        };

        unsafe {
            let d_in = if let Some(ids) = token_indices {
                if (self.fns.cu_memcpy_htod_async)(d_moe_tok_ids, ids.as_ptr() as *const c_void, k_tok * 4, stream) != CUDA_SUCCESS
                    || (self.fns.cu_memcpy_htod_async)(d_moe_weights, weights.as_ptr() as *const c_void, k_tok * 4, stream) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA HtoD tok_ids/weights failed in gpu_accumulate_moe_expert_resident",
                    ));
                }
                self.launch_moe_gather_rows(stream, d_normed, d_moe_in, d_moe_tok_ids, k_tok, hidden_dim)?;
                d_moe_in
            } else {
                d_normed
            };

            let gu_dp4a = if self.prefer_dp4a()
                && k_tok == 1
                && let Some(xq8) = d_x_q8
                && (Self::supports_dp4a_cols(gate.1, hidden_dim) || Self::supports_dp4a_cols(up.1, hidden_dim))
            {
                self.launch_quantize_q8_1(stream, d_in, xq8, hidden_dim)?;
                Some(xq8)
            } else {
                None
            };

            let gate_used_tc = self.launch_device_matmul_ex(
                stream, gate.0, gate.1, d_in, d_gate, ffn_dim, hidden_dim, k_tok, tc_bufs, false, gu_dp4a,
            )?;
            self.launch_device_matmul_ex(
                stream, up.0, up.1, d_in, d_up, ffn_dim, hidden_dim, k_tok, tc_bufs, gate_used_tc, gu_dp4a,
            )?;

            let down_dp4a = if self.prefer_dp4a()
                && k_tok == 1
                && let Some(xq8) = d_x_q8
                && Self::supports_dp4a_cols(down.1, ffn_dim)
            {
                Some(xq8)
            } else {
                None
            };
            if k_tok == 1
                && ffn_dim % 32 == 0
                && let Some(xq8) = down_dp4a
            {
                self.launch_swiglu_q8_1(stream, d_gate, d_up, xq8, ffn_dim)?;
            } else {
                let mut a_g = d_gate;
                let mut a_u = d_up;
                let mut a_n = (k_tok * ffn_dim) as u32;
                let mut params: [*mut c_void; 3] = [
                    (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_n as *mut u32) as *mut c_void,
                ];
                let grid_x = ((k_tok * ffn_dim) as u32).div_ceil(256).max(1);
                if (self.fns.cu_launch_kernel)(self.fn_swiglu_inplace_f32, grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA swiglu_inplace failed in MoE expert"));
                }
                if let Some(xq8) = down_dp4a {
                    self.launch_quantize_q8_1(stream, d_gate, xq8, ffn_dim)?;
                }
            }
            self.launch_device_matmul_ex(
                stream, down.0, down.1, d_gate, d_proj_out, hidden_dim, ffn_dim, k_tok, tc_bufs, false, down_dp4a,
            )?;

            if token_indices.is_some() {
                self.launch_moe_scatter_axpy_rows(stream, d_moe_accum, d_proj_out, d_moe_tok_ids, d_moe_weights, k_tok, hidden_dim)?;
            } else {
                self.launch_moe_axpy_inplace(stream, d_moe_accum, d_proj_out, weights[0], hidden_dim)?;
            }
        }
        Ok(())
    }

    /// Completes the MoE FFN block: either adds `d_moe_accum` directly into VRAM `d_hidden`
    /// (`host_out == None`, zero sync) or downloads `d_moe_accum` into `host_out` (`Some`) for hybrid layers.
    pub fn gpu_finish_moe_ffn_resident(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        host_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if batch_size == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let total = batch_size * hidden_dim;
        let bytes = total * 4;
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_finish_moe_ffn_resident",
                ));
            }
            let stream = ws.stream;
            let d_accum = ws.resident.d_moe_accum;
            if let Some(out) = host_out {
                if out.len() < total {
                    return Err(ComputeError::InvalidConfig(
                        "gpu_finish_moe_ffn_resident host_out too short",
                    ));
                }
                if (self.fns.cu_memcpy_dtoh_async)(
                    out.as_mut_ptr() as *mut c_void,
                    d_accum,
                    bytes,
                    stream,
                ) != CUDA_SUCCESS
                    || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA DtoH sync failed in gpu_finish_moe_ffn_resident",
                    ));
                }
            } else {
                let d_hidden = ws.resident.d_hidden;
                self.launch_add_inplace(stream, d_hidden, d_accum, total)?;
            }
        }
        Ok(())
    }

    /// Unified PagedAttention multi-slot layer forward supporting mixed chunked prefill and decode
    /// across `slot_block_tables.len()` active sequences in a single shared GEMM weight pass.
    pub fn gpu_forward_dense_layer_paged(
        &self,
        p: &GpuDenseLayerParams<'_>,
        slot_block_tables: &[&[u32]],
        slot_start_positions: &[usize],
        slot_token_counts: &[usize],
    ) -> Result<()> {
        let n_slots = slot_block_tables.len();
        if n_slots == 0
            || slot_start_positions.len() != n_slots
            || slot_token_counts.len() != n_slots
        {
            return Err(ComputeError::InvalidConfig(
                "gpu_forward_dense_layer_paged mismatched slot slices",
            ));
        }
        if p.has_q_gate {
            return Err(ComputeError::InvalidConfig(
                "gpu_forward_dense_layer_paged does not support has_q_gate",
            ));
        }
        let m: usize = slot_token_counts.iter().sum();
        if m == 0 {
            return Ok(());
        }
        let h = p.hidden_dim;
        let q_dim = p.n_heads.saturating_mul(p.head_dim);
        let kv_dim = p.n_kv_heads.saturating_mul(p.head_dim);
        let ffn_dim = p.w_gate.n_rows;
        let alloc_b = if (2..8).contains(&m) { 8 } else { m };

        let mut flat_bt: Vec<u32> = Vec::new();
        let mut slot_bt_offsets = Vec::with_capacity(n_slots);

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if p.layer_idx >= ws.resident.kv_n_layers
            || ws.resident.kv_k_layers[p.layer_idx] == 0
            || ws.resident.kv_v_layers[p.layer_idx] == 0
            || p.n_kv_heads != ws.resident.kv_n_kv_heads
            || p.head_dim != ws.resident.kv_head_dim
        {
            return Err(ComputeError::InvalidConfig(
                "gpu_forward_dense_layer_paged KV mismatch",
            ));
        }
        let total_phys_blocks = ws.resident.kv_max_seq_len / crate::kv_cache::KV_PAGE_TOKENS;
        for ((bt, &start_pos), &tok_cnt) in slot_block_tables
            .iter()
            .zip(slot_start_positions.iter())
            .zip(slot_token_counts.iter())
        {
            if tok_cnt == 0 {
                return Err(ComputeError::InvalidConfig(
                    "gpu_forward_dense_layer_paged slot token count cannot be zero",
                ));
            }
            let max_end_pos = start_pos.saturating_add(tok_cnt);
            let req_blocks = max_end_pos.div_ceil(crate::kv_cache::KV_PAGE_TOKENS);
            if bt.len() < req_blocks {
                return Err(ComputeError::InvalidConfig(
                    "gpu_forward_dense_layer_paged slot block table too short",
                ));
            }
            for &phys in *bt {
                if (phys as usize) >= total_phys_blocks {
                    return Err(ComputeError::InvalidConfig(
                        "gpu_forward_dense_layer_paged physical block ID out of bounds",
                    ));
                }
            }
            slot_bt_offsets.push(flat_bt.len());
            flat_bt.extend_from_slice(bt);
        }

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_forward_dense_layer_paged",
                ));
            }
            let stream = ws.stream;
            let bt_bytes = (flat_bt.len().max(1)) * std::mem::size_of::<u32>();
            let (
                d_hidden,
                d_normed,
                d_q,
                d_k,
                d_v,
                d_attn_out,
                d_proj_out,
                d_gate,
                d_up,
                d_block_tables,
                kv_k_base,
                kv_v_base,
                kv_ks_base,
                kv_vs_base,
                kv_mode,
            ) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_hidden, &mut res.hidden_cap, alloc_b * h * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, alloc_b * h * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_q, &mut res.q_cap, alloc_b * q_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_k, &mut res.k_cap, alloc_b * kv_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_v, &mut res.v_cap, alloc_b * kv_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, alloc_b * q_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, alloc_b * h * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_gate, &mut res.gate_cap, alloc_b * ffn_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_up, &mut res.up_cap, alloc_b * ffn_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_block_tables, &mut res.block_tables_cap, bt_bytes, 4096)?;
                let kv_mode = res.kv_mode;
                let kv_ks = if kv_mode.is_quantized() { res.kv_k_scales[p.layer_idx] } else { 0 };
                let kv_vs = if kv_mode.is_quantized() { res.kv_v_scales[p.layer_idx] } else { 0 };
                (
                    res.d_hidden,
                    res.d_normed,
                    res.d_q,
                    res.d_k,
                    res.d_v,
                    res.d_attn_out,
                    res.d_proj_out,
                    res.d_gate,
                    res.d_up,
                    res.d_block_tables,
                    res.kv_k_layers[p.layer_idx],
                    res.kv_v_layers[p.layer_idx],
                    kv_ks,
                    kv_vs,
                    kv_mode,
                )
            };

            if !flat_bt.is_empty()
                && (self.fns.cu_memcpy_htod_async)(
                    d_block_tables,
                    flat_bt.as_ptr() as *const c_void,
                    flat_bt.len() * std::mem::size_of::<u32>(),
                    stream,
                ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyHtoDAsync block tables failed in paged",
                ));
            }

            let d_attn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.attn_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_attn_norm, m, h, p.eps)?;

            let d_wq = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wq)?;
            self.launch_device_matmul_multi_slot(stream, d_wq, p.wq.ggml_type, d_normed, d_q, q_dim, h, m)?;
            let d_wk = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wk)?;
            self.launch_device_matmul_multi_slot(stream, d_wk, p.wk.ggml_type, d_normed, d_k, kv_dim, h, m)?;
            let d_wv = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wv)?;
            self.launch_device_matmul_multi_slot(stream, d_wv, p.wv.ggml_type, d_normed, d_v, kv_dim, h, m)?;

            if let Some(bq) = p.bq {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bq)?;
                self.launch_add_bias(stream, d_q, ptr, m * q_dim, q_dim)?;
            }
            if let Some(bk) = p.bk {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bk)?;
                self.launch_add_bias(stream, d_k, ptr, m * kv_dim, kv_dim)?;
            }
            if let Some(bv) = p.bv {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bv)?;
                self.launch_add_bias(stream, d_v, ptr, m * kv_dim, kv_dim)?;
            }
            if let Some(qn) = p.q_norm {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, qn)?;
                self.launch_qk_norm(stream, d_q, ptr, qn.len, m, p.n_heads, p.head_dim, p.eps)?;
            }
            if let Some(kn) = p.k_norm {
                let ptr = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, kn)?;
                self.launch_qk_norm(stream, d_k, ptr, kn.len, m, p.n_kv_heads, p.head_dim, p.eps)?;
            }

            let active_dim = p.rope_dim.clamp(2, p.head_dim) & !1;
            let half_rope = active_dim / 2;
            let inv_freq_scale = if p.freq_scale > 0.0 { 1.0 / p.freq_scale } else { 1.0 };
            let inv_dim_log2_base = (-2.0 / active_dim as f32) * p.freq_base.log2();
            let is_neox: u32 = if p.is_neox { 1 } else { 0 };
            let scale = 1.0f32 / (p.head_dim as f32).sqrt();

            let mut tok_cursor = 0usize;
            for ((&start_pos, &cb), &bt_off) in slot_start_positions
                .iter()
                .zip(slot_token_counts.iter())
                .zip(slot_bt_offsets.iter())
            {
                let d_q_s = d_q + (tok_cursor * q_dim * 4) as u64;
                let d_k_s = d_k + (tok_cursor * kv_dim * 4) as u64;
                let d_v_s = d_v + (tok_cursor * kv_dim * 4) as u64;
                let d_ao_s = d_attn_out + (tok_cursor * q_dim * 4) as u64;
                let a_bt = d_block_tables + (bt_off * std::mem::size_of::<u32>()) as u64;
                tok_cursor += cb;

                self.launch_rope(stream, d_q_s, cb, p.n_heads, p.head_dim, half_rope, start_pos, inv_freq_scale, inv_dim_log2_base, is_neox)?;
                self.launch_rope(stream, d_k_s, cb, p.n_kv_heads, p.head_dim, half_rope, start_pos, inv_freq_scale, inv_dim_log2_base, is_neox)?;

                self.launch_kv_append_paged_mode(
                    stream, kv_mode, kv_k_base, kv_ks_base, kv_v_base, kv_vs_base, d_k_s, d_v_s,
                    a_bt, kv_dim, start_pos, cb,
                )?;
                self.launch_flash_attn_paged_mode(
                    stream, kv_mode, d_q_s, kv_k_base, kv_ks_base, kv_v_base, kv_vs_base, d_ao_s,
                    a_bt, p.n_heads, p.n_kv_heads, p.head_dim, start_pos, cb, scale,
                )?;
            }

            let d_bo = match p.bo {
                Some(bo) => Some(Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, bo)?),
                None => None,
            };
            let d_ffn_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, p.ffn_norm)?;
            let d_wo = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.wo)?;
            self.launch_device_matmul_multi_slot(stream, d_wo, p.wo.ggml_type, d_attn_out, d_proj_out, h, q_dim, m)?;
            if let Some(bo_ptr) = d_bo {
                self.launch_add_bias(stream, d_proj_out, bo_ptr, m * h, h)?;
            }
            self.launch_add_inplace(stream, d_hidden, d_proj_out, m * h)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_ffn_norm, m, h, p.eps)?;

            let d_wgate = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_gate)?;
            self.launch_device_matmul_multi_slot(stream, d_wgate, p.w_gate.ggml_type, d_normed, d_gate, ffn_dim, h, m)?;
            let d_wup = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_up)?;
            self.launch_device_matmul_multi_slot(stream, d_wup, p.w_up.ggml_type, d_normed, d_up, ffn_dim, h, m)?;
            {
                let mut a_g = d_gate;
                let mut a_u = d_up;
                let mut a_n = (m * ffn_dim) as u32;
                let mut params: [*mut c_void; 3] = [
                    (&mut a_g as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_u as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_n as *mut u32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_swiglu_inplace_f32,
                    ((m * ffn_dim) as u32).div_ceil(256).max(1),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA swiglu failed in paged",
                    ));
                }
            }
            let d_wdown = Self::resolve_device_weight_ptr(&self.fns, &mut ws, p.w_down)?;
            self.launch_device_matmul_multi_slot(stream, d_wdown, p.w_down.ggml_type, d_gate, d_proj_out, h, ffn_dim, m)?;
            self.launch_add_inplace(stream, d_hidden, d_proj_out, m * h)?;
        }
        Ok(())
    }

    /// Copies one 16-token physical VRAM KV block across all layers (`src_block -> dst_block`)
    /// directly device-to-device for zero-CPU Copy-on-Write prefix forking.
    pub fn gpu_copy_kv_block(&self, src_block: u32, dst_block: u32) -> Result<()> {
        if src_block == dst_block {
            return Ok(());
        }
        let ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let res = &ws.resident;
        if res.kv_n_layers == 0 || res.kv_max_seq_len == 0 {
            return Ok(());
        }
        let page = crate::kv_cache::KV_PAGE_TOKENS;
        let total_blocks = res.kv_max_seq_len / page;
        if (src_block as usize) >= total_blocks || (dst_block as usize) >= total_blocks {
            return Err(ComputeError::InvalidConfig(
                "gpu_copy_kv_block physical block out of range",
            ));
        }
        let kv_dim = res.kv_n_kv_heads * res.kv_head_dim;
        let copy_dtod = self.fns.cu_memcpy_dtod_async.ok_or(ComputeError::InvalidConfig(
            "CUDA cuMemcpyDtoDAsync unavailable for CoW block copy",
        ))?;
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("cuCtxSetCurrent failed in gpu_copy_kv_block"));
            }
            let data_bytes = page * res.kv_mode.data_bytes_per_pos(kv_dim);
            let s_bytes = page * res.kv_mode.scale_bytes_per_pos(kv_dim);
            let src_off = (src_block as usize * data_bytes) as u64;
            let dst_off = (dst_block as usize * data_bytes) as u64;
            for l in 0..res.kv_n_layers {
                if res.kv_k_layers[l] == 0 || res.kv_v_layers[l] == 0 {
                    continue;
                }
                let _ = copy_dtod(res.kv_k_layers[l] + dst_off, res.kv_k_layers[l] + src_off, data_bytes, ws.stream);
                let _ = copy_dtod(res.kv_v_layers[l] + dst_off, res.kv_v_layers[l] + src_off, data_bytes, ws.stream);
                if res.kv_mode.is_quantized() {
                    let s_src = (src_block as usize * s_bytes) as u64;
                    let s_dst = (dst_block as usize * s_bytes) as u64;
                    let _ = copy_dtod(res.kv_k_scales[l] + s_dst, res.kv_k_scales[l] + s_src, s_bytes, ws.stream);
                    let _ = copy_dtod(res.kv_v_scales[l] + s_dst, res.kv_v_scales[l] + s_src, s_bytes, ws.stream);
                }
            }
        }
        Ok(())
    }

    /// Finalizes a GPU-resident multi-slot decode step: computes `output_norm` + batched `lm_head`
    /// for all `batch_size` slots in ONE weight read and copies `batch_size * vocab_size` logits
    /// back with a single `cuStreamSynchronize`.
    pub fn gpu_finish_forward_multi_lm(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        hidden_out: &mut [f32],
        lm_head: GpuLmHeadParams<'_>,
    ) -> Result<()> {
        let vocab_size = lm_head.lm_head.n_rows;
        if batch_size == 0
            || hidden_out.len() != batch_size * hidden_dim
            || lm_head.logits_out.len() != batch_size * vocab_size
        {
            return Err(ComputeError::InvalidConfig(
                "gpu_finish_forward_multi_lm dimension mismatch",
            ));
        }
        let alloc_b = if (2..8).contains(&batch_size) { 8 } else { batch_size };
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed in gpu_finish_forward_multi_lm",
                ));
            }
            let stream = ws.stream;
            let (d_hidden, d_normed, d_logits) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_normed, &mut res.normed_cap, alloc_b * hidden_dim * 4, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_logits, &mut res.logits_cap, alloc_b * vocab_size * 4, 4096)?;
                (res.d_hidden, res.d_normed, res.d_logits)
            };
            let d_out_norm = Self::resolve_device_f32_vec_ptr(&self.fns, &mut ws, lm_head.output_norm)?;
            self.launch_rmsnorm(stream, d_normed, d_hidden, d_out_norm, batch_size, hidden_dim, lm_head.eps)?;
            let d_lm_w = Self::resolve_device_weight_ptr(&self.fns, &mut ws, lm_head.lm_head)?;
            self.launch_device_matmul_multi_slot(
                stream,
                d_lm_w,
                lm_head.lm_head.ggml_type,
                d_normed,
                d_logits,
                vocab_size,
                hidden_dim,
                batch_size,
            )?;
            if let Some(cap) = lm_head.final_logit_softcap && cap > 0.0 {
                self.launch_softcap_inplace(stream, d_logits, batch_size * vocab_size, cap)?;
            }
            if (self.fns.cu_memcpy_dtoh_async)(
                hidden_out.as_mut_ptr() as *mut c_void,
                d_hidden,
                std::mem::size_of_val(hidden_out),
                stream,
            ) != CUDA_SUCCESS
                || (self.fns.cu_memcpy_dtoh_async)(
                    lm_head.logits_out.as_mut_ptr() as *mut c_void,
                    d_logits,
                    std::mem::size_of_val(lm_head.logits_out),
                    stream,
                ) != CUDA_SUCCESS
                || (self.fns.cu_stream_synchronize)(stream) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA DtoH/sync failed in gpu_finish_forward_multi_lm",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_device_matmul_multi_slot(
        &self,
        stream: CUstream,
        d_w: CUdeviceptr,
        weight_type: GgmlType,
        d_x: CUdeviceptr,
        d_y: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch_size: usize,
    ) -> Result<()> {
        if (2..8).contains(&batch_size) && matches!(weight_type, GgmlType::Q4_K | GgmlType::Q6_K) {
            let func_b8 = if weight_type == GgmlType::Q4_K {
                self.fn_matmul_q4_k_b8
            } else {
                self.fn_matmul_q6_k_b8
            };
            let grid_x = (n_rows as u32).div_ceil(4).max(1);
            let mut arg_w = d_w;
            let mut arg_x = d_x;
            let mut arg_y = d_y;
            let mut arg_rows = n_rows as u32;
            let mut arg_cols = n_cols as u32;
            let mut params: [*mut c_void; 5] = [
                (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_rows as *mut u32) as *mut c_void,
                (&mut arg_cols as *mut u32) as *mut c_void,
            ];
            unsafe {
                if (self.fns.cu_launch_kernel)(
                    func_b8,
                    grid_x,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel multi_slot padded b8 failed",
                    ));
                }
            }
            return Ok(());
        }
        unsafe {
            self.launch_device_matmul(stream, d_w, weight_type, d_x, d_y, n_rows, n_cols, batch_size, None)
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    /// Test helper: compares `cipanion_kv_append_q8_paged` + `cipanion_flash_attn_q8_paged` using a
    /// non-contiguous physical block table against contiguous `cipanion_flash_attn_q8_batch`.
    pub fn test_paged_flash_attn_parity(
        &self,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        block_table: &[u32],
        q_host: &[f32],
        k_host: &[f32],
        v_host: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        let max_phys_blk = block_table.iter().copied().max().unwrap_or(0) as usize + 1;
        let cap_tokens = (max_phys_blk * crate::kv_cache::KV_PAGE_TOKENS).max(seq_len);
        assert!(self.init_gpu_resident_kv(1, n_kv_heads, head_dim, cap_tokens));
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut out_ref = vec![0.0f32; seq_len * q_dim];
        let mut out_paged = vec![0.0f32; seq_len * q_dim];
        unsafe {
            (self.fns.cu_ctx_set_current)(self.context);
            let stream = ws.stream;
            let res = &mut ws.resident;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_q, &mut res.q_cap, seq_len * q_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_k, &mut res.k_cap, seq_len * kv_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_v, &mut res.v_cap, seq_len * kv_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, seq_len * q_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_block_tables, &mut res.block_tables_cap, block_table.len() * 4, 4096)?;
            (self.fns.cu_memcpy_htod_async)(res.d_q, q_host.as_ptr() as *const c_void, seq_len * q_dim * 4, stream);
            (self.fns.cu_memcpy_htod_async)(res.d_k, k_host.as_ptr() as *const c_void, seq_len * kv_dim * 4, stream);
            (self.fns.cu_memcpy_htod_async)(res.d_v, v_host.as_ptr() as *const c_void, seq_len * kv_dim * 4, stream);
            (self.fns.cu_memcpy_htod_async)(res.d_block_tables, block_table.as_ptr() as *const c_void, block_table.len() * 4, stream);

            // 1. Reference contiguous KV append + attention.
            let mut a_kq = res.kv_k_layers[0];
            let mut a_ks = res.kv_k_scales[0];
            let mut a_vq = res.kv_v_layers[0];
            let mut a_vs = res.kv_v_scales[0];
            let mut a_ki = res.d_k;
            let mut a_vi = res.d_v;
            let mut a_kvd = kv_dim as u32;
            let mut a_sp0 = 0u32;
            let mut a_tot = seq_len as u32;
            let mut kv_p: [*mut c_void; 9] = [
                (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                (&mut a_kvd as *mut u32) as *mut c_void,
                (&mut a_sp0 as *mut u32) as *mut c_void,
                (&mut a_tot as *mut u32) as *mut c_void,
            ];
            (self.fns.cu_launch_kernel)(self.fn_kv_append_q8, ((seq_len * (kv_dim / 32)) as u32).max(1), 1, 1, 32, 1, 1, 0, stream, kv_p.as_mut_ptr(), std::ptr::null_mut());

            let mut a_q = res.d_q;
            let mut a_out = res.d_attn_out;
            let mut a_nh = n_heads as u32;
            let mut a_nkv = n_kv_heads as u32;
            let mut a_hd = head_dim as u32;
            let mut a_sc = 1.0f32 / (head_dim as f32).sqrt();
            let mut fa_p: [*mut c_void; 12] = [
                (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                (&mut a_nh as *mut u32) as *mut c_void,
                (&mut a_nkv as *mut u32) as *mut c_void,
                (&mut a_hd as *mut u32) as *mut c_void,
                (&mut a_sp0 as *mut u32) as *mut c_void,
                (&mut a_tot as *mut u32) as *mut c_void,
                (&mut a_sc as *mut f32) as *mut c_void,
            ];
            (self.fns.cu_launch_kernel)(self.fn_flash_attn_q8_batch, n_heads as u32, seq_len as u32, 1, 256, 1, 1, 0, stream, fa_p.as_mut_ptr(), std::ptr::null_mut());
            (self.fns.cu_memcpy_dtoh_async)(out_ref.as_mut_ptr() as *mut c_void, res.d_attn_out, seq_len * q_dim * 4, stream);
            (self.fns.cu_stream_synchronize)(stream);

            // 2. Paged KV append + attention via scrambled physical block table!
            let mut a_bt = res.d_block_tables;
            let mut kv_paged_p: [*mut c_void; 10] = [
                (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                (&mut a_kvd as *mut u32) as *mut c_void,
                (&mut a_sp0 as *mut u32) as *mut c_void,
                (&mut a_tot as *mut u32) as *mut c_void,
            ];
            let rc_append = (self.fns.cu_launch_kernel)(self.fn_kv_append_q8_paged, ((seq_len * (kv_dim / 32)) as u32).max(1), 1, 1, 32, 1, 1, 0, stream, kv_paged_p.as_mut_ptr(), std::ptr::null_mut());
            assert_eq!(rc_append, CUDA_SUCCESS, "kv_append_q8_paged failed: {rc_append}");

            let mut fa_paged_p: [*mut c_void; 13] = [
                (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                (&mut a_nh as *mut u32) as *mut c_void,
                (&mut a_nkv as *mut u32) as *mut c_void,
                (&mut a_hd as *mut u32) as *mut c_void,
                (&mut a_sp0 as *mut u32) as *mut c_void,
                (&mut a_tot as *mut u32) as *mut c_void,
                (&mut a_sc as *mut f32) as *mut c_void,
            ];
            let rc_fa = (self.fns.cu_launch_kernel)(self.fn_flash_attn_q8_paged, n_heads as u32, seq_len as u32, 1, 256, 1, 1, 0, stream, fa_paged_p.as_mut_ptr(), std::ptr::null_mut());
            assert_eq!(rc_fa, CUDA_SUCCESS, "flash_attn_q8_paged failed: {rc_fa}");
            (self.fns.cu_memcpy_dtoh_async)(out_paged.as_mut_ptr() as *mut c_void, res.d_attn_out, seq_len * q_dim * 4, stream);
            (self.fns.cu_stream_synchronize)(stream);
        }
        Ok((out_ref, out_paged))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    /// Test helper: compares `flash_attn_prefill_tc_q8` against `flash_attn_q8_batch` on identical GPU buffers.
    pub fn test_flash_attn_prefill_tc_parity(
        &self,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        batch_size: usize,
        start_pos: usize,
        q_host: &[f32],
        k_host: &[f32],
        v_host: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let total_seq = start_pos + batch_size;
        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        assert!(self.init_gpu_resident_kv(1, n_kv_heads, head_dim, total_seq));
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut out_ref = vec![0.0f32; batch_size * q_dim];
        let mut out_tc = vec![0.0f32; batch_size * q_dim];
        unsafe {
            (self.fns.cu_ctx_set_current)(self.context);
            let stream = ws.stream;
            let res = &mut ws.resident;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_q, &mut res.q_cap, batch_size * q_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_k, &mut res.k_cap, total_seq * kv_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_v, &mut res.v_cap, total_seq * kv_dim * 4, 4096)?;
            Self::ensure_device_buf(&self.fns, stream, &mut res.d_attn_out, &mut res.attn_out_cap, batch_size * q_dim * 4, 4096)?;
            (self.fns.cu_memcpy_htod_async)(res.d_q, q_host.as_ptr() as *const c_void, batch_size * q_dim * 4, stream);
            (self.fns.cu_memcpy_htod_async)(res.d_k, k_host.as_ptr() as *const c_void, total_seq * kv_dim * 4, stream);
            (self.fns.cu_memcpy_htod_async)(res.d_v, v_host.as_ptr() as *const c_void, total_seq * kv_dim * 4, stream);
            let mut a_kq = res.kv_k_layers[0];
            let mut a_ks = res.kv_k_scales[0];
            let mut a_vq = res.kv_v_layers[0];
            let mut a_vs = res.kv_v_scales[0];
            let mut a_ki = res.d_k;
            let mut a_vi = res.d_v;
            let mut a_kvd = kv_dim as u32;
            let mut a_sp0 = 0u32;
            let mut a_tot = total_seq as u32;
            let mut kv_p: [*mut c_void; 9] = [
                (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                (&mut a_kvd as *mut u32) as *mut c_void,
                (&mut a_sp0 as *mut u32) as *mut c_void,
                (&mut a_tot as *mut u32) as *mut c_void,
            ];
            (self.fns.cu_launch_kernel)(self.fn_kv_append_q8, ((total_seq * (kv_dim / 32)) as u32).max(1), 1, 1, 32, 1, 1, 0, stream, kv_p.as_mut_ptr(), std::ptr::null_mut());

            let mut a_q = res.d_q;
            let mut a_out = res.d_attn_out;
            let mut a_nh = n_heads as u32;
            let mut a_nkv = n_kv_heads as u32;
            let mut a_hd = head_dim as u32;
            let mut a_st = start_pos as u32;
            let mut a_bs = batch_size as u32;
            let mut a_sc = 1.0f32 / (head_dim as f32).sqrt();
            let mut fa_p: [*mut c_void; 12] = [
                (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                (&mut a_nh as *mut u32) as *mut c_void,
                (&mut a_nkv as *mut u32) as *mut c_void,
                (&mut a_hd as *mut u32) as *mut c_void,
                (&mut a_st as *mut u32) as *mut c_void,
                (&mut a_bs as *mut u32) as *mut c_void,
                (&mut a_sc as *mut f32) as *mut c_void,
            ];
            (self.fns.cu_launch_kernel)(self.fn_flash_attn_q8_batch, n_heads as u32, batch_size as u32, 1, 256, 1, 1, 0, stream, fa_p.as_mut_ptr(), std::ptr::null_mut());
            (self.fns.cu_memcpy_dtoh_async)(out_ref.as_mut_ptr() as *mut c_void, res.d_attn_out, batch_size * q_dim * 4, stream);
            (self.fns.cu_stream_synchronize)(stream);

            let rc_tc = (self.fns.cu_launch_kernel)(self.fn_flash_attn_prefill_tc_q8, n_heads as u32, (batch_size as u32).div_ceil(16), 1, 128, 1, 1, 0, stream, fa_p.as_mut_ptr(), std::ptr::null_mut());
            assert_eq!(rc_tc, CUDA_SUCCESS, "tc launch failed: {rc_tc}");
            (self.fns.cu_memcpy_dtoh_async)(out_tc.as_mut_ptr() as *mut c_void, res.d_attn_out, batch_size * q_dim * 4, stream);
            (self.fns.cu_stream_synchronize)(stream);
        }
        Ok((out_ref, out_tc))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn test_tc_quantized_matmul(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x_batch: &[f32],
        batch_size: usize,
        out_batch: &mut [f32],
    ) -> Result<()> {
        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("cuCtxSetCurrent failed"));
            }
            let stream = ws.stream;
            let x_bytes = std::mem::size_of_val(x_batch);
            let y_bytes = std::mem::size_of_val(out_batch);
            let tc_x_bytes = batch_size * n_cols * 2;
            let tc_w_bytes = (n_rows * n_cols * 2).min(32 * 1024 * 1024);
            let (d_x, d_y, d_tc_x, d_tc_w, tc_w_cap) = {
                let res = &mut ws.resident;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_hidden, &mut res.hidden_cap, x_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_proj_out, &mut res.proj_out_cap, y_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_tc_x_f16, &mut res.tc_x_f16_cap, tc_x_bytes, 4096)?;
                Self::ensure_device_buf(&self.fns, stream, &mut res.d_tc_w_f16, &mut res.tc_w_f16_cap, tc_w_bytes, 65_536)?;
                (res.d_hidden, res.d_proj_out, res.d_tc_x_f16, res.d_tc_w_f16, res.tc_w_f16_cap)
            };
            let d_w = Self::upload_scratch_w(&self.fns, &mut ws, weight_bytes)?;
            let _ = (self.fns.cu_memcpy_htod_async)(d_x, x_batch.as_ptr() as *const c_void, x_bytes, stream);
            self.launch_device_matmul(
                stream,
                d_w,
                weight_type,
                d_x,
                d_y,
                n_rows,
                n_cols,
                batch_size,
                Some(TcGemmCtx {
                    d_tc_x_f16: d_tc_x,
                    d_tc_w_f16: d_tc_w,
                    tc_w_cap,
                    cublaslt: None,
                }),
            )?;
            let _ = (self.fns.cu_memcpy_dtoh_async)(out_batch.as_mut_ptr() as *mut c_void, d_y, y_bytes, stream);
            let _ = (self.fns.cu_stream_synchronize)(stream);
        }
        Ok(())
    }

    unsafe fn ensure_device_buf(
        fns: &CudaDriverFns,
        stream: CUstream,
        ptr: &mut CUdeviceptr,
        cap: &mut usize,
        min_bytes: usize,
        align: usize,
    ) -> Result<()> {
        if *cap >= min_bytes && *ptr != 0 {
            return Ok(());
        }
        unsafe {
            if *ptr != 0 {
                let _ = (fns.cu_stream_synchronize)(stream);
                let _ = (fns.cu_mem_free)(*ptr);
                *ptr = 0;
                *cap = 0;
            }
            let alloc_len = min_bytes.max(align).next_multiple_of(align);
            if (fns.cu_mem_alloc)(ptr, alloc_len) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemAlloc resident scratch buffer failed",
                ));
            }
            *cap = alloc_len;
        }
        Ok(())
    }

    /// Looks up `cache_key` in the Tier-1 VRAM cache, inserts it if budget permits, or performs
    /// frequency-gated hot-weight promotion (evicting colder unpinned weights once a repeatedly
    /// accessed MoE expert or streaming weight reaches `heat >= 3`).
    unsafe fn try_cache_or_promote_weight(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        cache_key: (usize, u128),
        bytes: &[u8],
        pinned: bool,
    ) -> Result<Option<CUdeviceptr>> {
        let w_bytes = bytes.len();
        ws.vram_cache_tick = ws.vram_cache_tick.saturating_add(1);
        let tick = ws.vram_cache_tick;

        if let Some(entry) = ws.vram_cache.get_mut(&cache_key) {
            entry.access_count = entry.access_count.saturating_add(1);
            entry.last_tick = tick;
            ws.vram_cache_hits = ws.vram_cache_hits.saturating_add(1);
            return Ok(Some(entry.ptr));
        }

        unsafe {
            // Fast path: fits directly inside remaining VRAM cache budget (guarded on Windows WDDM
            // so live desktop compositor/scratch spikes never force slow PCIe shared-memory paging).
            #[cfg_attr(not(target_os = "windows"), allow(unused_mut))]
            let mut allow_fast_cache =
                pinned || ws.vram_cache_bytes.saturating_add(w_bytes) <= ws.vram_cache_budget;
            #[cfg(target_os = "windows")]
            if allow_fast_cache && !pinned && w_bytes >= 8 * 1024 * 1024 {
                let mut free_now = 0usize;
                let mut total_now = 0usize;
                if let Some(get_info) = fns.cu_mem_get_info
                    && get_info(&mut free_now, &mut total_now) == CUDA_SUCCESS
                    && free_now > 0
                {
                    let reserve = compute_adaptive_vram_reserve(
                        free_now,
                        total_now,
                        ws.vram_cache_bytes,
                        true,
                    );
                    if free_now < w_bytes.saturating_add(reserve) {
                        ws.vram_cache_budget = ws.vram_cache_bytes;
                        allow_fast_cache = false;
                    }
                }
            }
            if allow_fast_cache {
                let alloc_bytes = w_bytes.max(16);
                let mut dev_ptr: CUdeviceptr = 0;
                if (fns.cu_mem_alloc)(&mut dev_ptr, alloc_bytes) == CUDA_SUCCESS {
                    if (fns.cu_memcpy_htod_async)(
                        dev_ptr,
                        bytes.as_ptr() as *const c_void,
                        w_bytes,
                        ws.stream,
                    ) != CUDA_SUCCESS
                    {
                        let _ = (fns.cu_mem_free)(dev_ptr);
                        return Err(ComputeError::InvalidConfig(
                            "CUDA cuMemcpyHtoDAsync resident weight failed",
                        ));
                    }
                    ws.vram_cache.insert(
                        cache_key,
                        VramCacheEntry {
                            ptr: dev_ptr,
                            bytes: w_bytes,
                            access_count: 1,
                            last_tick: tick,
                            pinned,
                            owns_allocation: true,
                        },
                    );
                    ws.vram_cache_bytes = ws.vram_cache_bytes.saturating_add(w_bytes);
                    ws.vram_cache_misses = ws.vram_cache_misses.saturating_add(1);
                    return Ok(Some(dev_ptr));
                }
            }

            // Tier-1 Hot-Weight Promotion: never evict half the GPU cache for a single giant tensor
            // (e.g. 500 MiB `lm_head`), but DO promote hot MoE experts / streaming weights whose
            // miss heat exceeds colder unpinned resident entries!
            if !pinned && w_bytes > 0 && w_bytes <= ws.vram_cache_budget / 2 {
                if ws.vram_miss_heat.len() >= 4096 && !ws.vram_miss_heat.contains_key(&cache_key) {
                    ws.vram_miss_heat.retain(|_, count| {
                        *count /= 2;
                        *count > 0
                    });
                }
                let heat = {
                    let h = ws.vram_miss_heat.entry(cache_key).or_insert(0);
                    *h = h.saturating_add(1);
                    *h
                };
                if heat >= 3 {
                    let needed = ws
                        .vram_cache_bytes
                        .saturating_add(w_bytes)
                        .saturating_sub(ws.vram_cache_budget);
                    let mut candidates: Vec<((usize, u128), u64, u64, usize)> = ws
                        .vram_cache
                        .iter()
                        // Strict anti-thrashing margin (+2): prevents uniform dense streaming layers
                        // from evicting each other cyclically while hot MoE experts promote cleanly.
                        .filter(|(_, e)| !e.pinned && e.owns_allocation && e.access_count.saturating_add(2) <= heat as u64)
                        .map(|(&k, e)| (k, e.access_count, e.last_tick, e.bytes))
                        .collect();
                    candidates.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
                    let reclaimable: usize = candidates.iter().map(|c| c.3).sum();
                    if reclaimable >= needed {
                        let _ = (fns.cu_stream_synchronize)(ws.stream);
                        Self::destroy_all_graphs(fns, &mut ws.resident);
                        let mut freed = 0usize;
                        for (vkey, _, _, _) in candidates {
                            if let Some(evicted) = ws.vram_cache.remove(&vkey) {
                                if evicted.owns_allocation && evicted.ptr != 0 {
                                    let _ = (fns.cu_mem_free)(evicted.ptr);
                                }
                                ws.vram_cache_bytes =
                                    ws.vram_cache_bytes.saturating_sub(evicted.bytes);
                                freed = freed.saturating_add(evicted.bytes);
                                if freed >= needed {
                                    break;
                                }
                            }
                        }
                        let mut dev_ptr: CUdeviceptr = 0;
                        if (fns.cu_mem_alloc)(&mut dev_ptr, w_bytes) == CUDA_SUCCESS {
                            if (fns.cu_memcpy_htod_async)(
                                dev_ptr,
                                bytes.as_ptr() as *const c_void,
                                w_bytes,
                                ws.stream,
                            ) != CUDA_SUCCESS
                            {
                                let _ = (fns.cu_mem_free)(dev_ptr);
                                return Err(ComputeError::InvalidConfig(
                                    "CUDA cuMemcpyHtoDAsync hot weight promotion failed",
                                ));
                            }
                            ws.vram_miss_heat.remove(&cache_key);
                            ws.vram_cache.insert(
                                cache_key,
                                VramCacheEntry {
                                    ptr: dev_ptr,
                                    bytes: w_bytes,
                                    access_count: heat as u64,
                                    last_tick: tick,
                                    pinned: false,
                                    owns_allocation: true,
                                },
                            );
                            ws.vram_cache_bytes = ws.vram_cache_bytes.saturating_add(w_bytes);
                            ws.vram_cache_misses = ws.vram_cache_misses.saturating_add(1);
                            ws.vram_hot_promotions = ws.vram_hot_promotions.saturating_add(1);
                            return Ok(Some(dev_ptr));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    fn resident_ptr_sig(res: &GpuResidentState) -> u64 {
        let mut sig: u64 = 0xcbf2_9ce4_8422_2325;
        for v in [
            res.d_pos,
            res.d_hidden,
            res.d_normed,
            res.d_q,
            res.d_k,
            res.d_v,
            res.d_attn_out,
            res.d_proj_out,
            res.d_gate,
            res.d_up,
            res.d_logits,
            res.d_argmax_part_val,
            res.d_argmax_part_idx,
            res.d_argmax_tok,
            res.d_x_q8_1,
            res.d_fa_partial,
            res.d_q_gate,
            res.d_attn_gate,
            res.d_dn_qkv,
            res.d_dn_conv_out,
            res.deltanet_conv_hist.len() as u64,
            res.deltanet_ssm_state.len() as u64,
            res.kv_n_layers as u64,
            res.kv_k_layers.first().copied().unwrap_or(0),
            res.kv_v_layers.first().copied().unwrap_or(0),
        ] {
            sig ^= v;
            sig = sig.wrapping_mul(0x0000_0100_0000_01b3);
        }
        sig
    }

    unsafe fn destroy_full_decode_graph(fns: &CudaDriverFns, res: &mut GpuResidentState) {
        if let Some(g) = res.full_decode_graph.take()
            && !g.exec.is_null()
            && let Some(destroy_exec) = fns.cu_graph_exec_destroy
        {
            unsafe {
                let _ = destroy_exec(g.exec);
            }
        }
    }

    unsafe fn destroy_all_graphs(fns: &CudaDriverFns, res: &mut GpuResidentState) {
        unsafe {
            Self::destroy_full_decode_graph(fns, res);
            if let Some(destroy_exec) = fns.cu_graph_exec_destroy {
                for (_, exec) in res.ffn_graphs.drain() {
                    if !exec.is_null() {
                        let _ = destroy_exec(exec);
                    }
                }
            } else {
                res.ffn_graphs.clear();
            }
        }
    }

    /// Pure read-only VRAM cache lookup (zero `cuMemAlloc`, zero HtoD) safe during CUDA Graph capture.
    fn lookup_cached_weight_only(
        ws: &mut DeviceWorkspace,
        w: GpuMatrixRef<'_>,
    ) -> Option<CUdeviceptr> {
        let cache_key = (w.bytes.len(), weight_fingerprint_128(w.bytes));
        let entry = ws.vram_cache.get_mut(&cache_key)?;
        ws.vram_cache_tick = ws.vram_cache_tick.saturating_add(1);
        entry.access_count = entry.access_count.saturating_add(1);
        entry.last_tick = ws.vram_cache_tick;
        ws.vram_cache_hits = ws.vram_cache_hits.saturating_add(1);
        Some(entry.ptr)
    }

    /// Pure read-only 1D F32 vector cache lookup (zero `cuMemAlloc`, zero HtoD) safe during CUDA Graph capture.
    fn lookup_cached_f32_vec_only(
        ws: &mut DeviceWorkspace,
        v: GpuVectorRef<'_>,
    ) -> Option<CUdeviceptr> {
        let tag: u128 = if v.ggml_type == GgmlType::F32 {
            0xF321_D1D1_0000_0001
        } else {
            0xF321_D1D1_0000_0002
        };
        let cache_key = (v.bytes.len(), weight_fingerprint_128(v.bytes) ^ tag);
        let entry = ws.vram_cache.get_mut(&cache_key)?;
        ws.vram_cache_tick = ws.vram_cache_tick.saturating_add(1);
        entry.access_count = entry.access_count.saturating_add(1);
        entry.last_tick = ws.vram_cache_tick;
        ws.vram_cache_hits = ws.vram_cache_hits.saturating_add(1);
        Some(entry.ptr)
    }

    unsafe fn try_resolve_cached_weight_ptr(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        w: GpuMatrixRef<'_>,
    ) -> Result<Option<CUdeviceptr>> {
        let w_bytes = w.bytes.len();
        let cache_key = (w_bytes, weight_fingerprint_128(w.bytes));
        unsafe { Self::try_cache_or_promote_weight(fns, ws, cache_key, w.bytes, false) }
    }

    unsafe fn resolve_device_weight_ptr(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        w: GpuMatrixRef<'_>,
    ) -> Result<CUdeviceptr> {
        unsafe {
            if let Some(ptr) = Self::try_resolve_cached_weight_ptr(fns, ws, w)? {
                return Ok(ptr);
            }
            Self::upload_scratch_w(fns, ws, w.bytes)
        }
    }

    unsafe fn resolve_device_f32_vec_ptr(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        v: GpuVectorRef<'_>,
    ) -> Result<CUdeviceptr> {
        let tag: u128 = if v.ggml_type == GgmlType::F32 {
            0xF321_D1D1_0000_0001
        } else {
            0xF321_D1D1_0000_0002
        };
        let cache_key = (v.bytes.len(), weight_fingerprint_128(v.bytes) ^ tag);
        if let Some(entry) = ws.vram_cache.get_mut(&cache_key) {
            ws.vram_cache_tick = ws.vram_cache_tick.saturating_add(1);
            entry.access_count = entry.access_count.saturating_add(1);
            entry.last_tick = ws.vram_cache_tick;
            ws.vram_cache_hits = ws.vram_cache_hits.saturating_add(1);
            return Ok(entry.ptr);
        }
        let mut owned_f32: Vec<f32> = Vec::new();
        let raw_bytes: &[u8] = if v.ggml_type == GgmlType::F32 {
            v.bytes
        } else {
            owned_f32.resize(v.len, 0.0);
            dequantize_row(v.bytes, v.ggml_type, &mut owned_f32)?;
            unsafe {
                std::slice::from_raw_parts(
                    owned_f32.as_ptr() as *const u8,
                    owned_f32.len() * std::mem::size_of::<f32>(),
                )
            }
        };
        unsafe {
            if let Some(ptr) =
                Self::try_cache_or_promote_weight(fns, ws, cache_key, raw_bytes, true)?
            {
                return Ok(ptr);
            }
            Self::upload_scratch_w(fns, ws, raw_bytes)
        }
    }

    #[inline]
    fn dp4a_block_align(weight_type: GgmlType) -> usize {
        match weight_type {
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => 256,
            GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::IQ4_NL
            | GgmlType::MXFP4 => 32,
            _ => 0,
        }
    }

    #[inline]
    fn supports_dp4a_cols(weight_type: GgmlType, n_cols: usize) -> bool {
        let align = Self::dp4a_block_align(weight_type);
        align != 0 && n_cols >= 256 && n_cols % align == 0
    }

    unsafe fn launch_quantize_q8_1(
        &self,
        stream: CUstream,
        d_src: CUdeviceptr,
        d_dst: CUdeviceptr,
        n_cols: usize,
    ) -> Result<()> {
        let n_blocks = (n_cols / 32) as u32;
        if n_blocks == 0 {
            return Ok(());
        }
        let mut a_src = d_src;
        let mut a_dst = d_dst;
        let mut a_nb = n_blocks;
        let mut params: [*mut c_void; 3] = [
            (&mut a_src as *mut CUdeviceptr) as *mut c_void,
            (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
            (&mut a_nb as *mut u32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_quantize_f32_to_q8_1,
                n_blocks.div_ceil(4).max(1),
                1,
                1,
                128,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel quantize_f32_to_q8_1 failed",
                ));
            }
        }
        Ok(())
    }

    fn prepare_tc_gemm_ctx(
        &self,
        stream: CUstream,
        res: &mut GpuResidentState,
        batch_len: usize,
        max_k: usize,
    ) -> Option<TcGemmCtx> {
        if batch_len < 8 || max_k == 0 {
            return None;
        }
        if !res.cublaslt_init_attempted {
            res.cublaslt_init_attempted = true;
            if let Some(lt) = crate::distributed::CublasLtProbe::probe()
                && let Ok(handle) = unsafe { lt.create_handle() }
            {
                res.cublaslt_handle = handle;
            }
        }
        let cublaslt = if !res.cublaslt_handle.is_null() {
            if res.cublaslt_ws_cap == 0 {
                let mut alloc_ok = unsafe {
                    Self::ensure_device_buf(
                        &self.fns,
                        stream,
                        &mut res.d_cublaslt_ws,
                        &mut res.cublaslt_ws_cap,
                        32 * 1024 * 1024,
                        65_536,
                    )
                }
                .is_ok();
                if !alloc_ok {
                    alloc_ok = unsafe {
                        Self::ensure_device_buf(
                            &self.fns,
                            stream,
                            &mut res.d_cublaslt_ws,
                            &mut res.cublaslt_ws_cap,
                            8 * 1024 * 1024,
                            65_536,
                        )
                    }
                    .is_ok();
                }
                let _ = alloc_ok;
            }
            Some(CublasLtCallCtx {
                handle: res.cublaslt_handle,
                d_ws: res.d_cublaslt_ws,
                ws_bytes: res.cublaslt_ws_cap,
            })
        } else {
            None
        };

        if cublaslt.is_none() && (batch_len < 16 || max_k % 16 != 0) {
            return None;
        }
        let tc_rows = if cublaslt.is_some() {
            batch_len
        } else {
            batch_len & !15
        };
        if tc_rows == 0 {
            return None;
        }
        let tc_x_bytes = tc_rows.saturating_mul(max_k).saturating_mul(2);
        #[allow(non_snake_case)]
        let TC_W_STRIP_BYTES: usize = self.tc_strip_bytes();
        let ok_x = unsafe {
            Self::ensure_device_buf(
                &self.fns,
                stream,
                &mut res.d_tc_x_f16,
                &mut res.tc_x_f16_cap,
                tc_x_bytes,
                4096,
            )
        }
        .is_ok();
        let ok_w = ok_x
            && unsafe {
                Self::ensure_device_buf(
                    &self.fns,
                    stream,
                    &mut res.d_tc_w_f16,
                    &mut res.tc_w_f16_cap,
                    TC_W_STRIP_BYTES,
                    65_536,
                )
            }
            .is_ok();
        if ok_w {
            Some(TcGemmCtx {
                d_tc_x_f16: res.d_tc_x_f16,
                d_tc_w_f16: res.d_tc_w_f16,
                tc_w_cap: res.tc_w_f16_cap,
                cublaslt,
            })
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_device_matmul(
        &self,
        stream: CUstream,
        d_w: CUdeviceptr,
        weight_type: GgmlType,
        d_x: CUdeviceptr,
        d_y: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch_size: usize,
        tc_bufs: Option<TcGemmCtx>,
    ) -> Result<()> {
        let _ = unsafe {
            self.launch_device_matmul_ex(
                stream,
                d_w,
                weight_type,
                d_x,
                d_y,
                n_rows,
                n_cols,
                batch_size,
                tc_bufs,
                false,
                None,
            )?
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_device_matmul_ex(
        &self,
        stream: CUstream,
        d_w: CUdeviceptr,
        weight_type: GgmlType,
        d_x: CUdeviceptr,
        d_y: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch_size: usize,
        tc_bufs: Option<TcGemmCtx>,
        reuse_x_f16: bool,
        d_x_q8_1: Option<CUdeviceptr>,
    ) -> Result<bool> {
        let warps = self.dispatch_warps_per_cta();
        let block_x = warps * 32;
        let grid_x = (n_rows as u32).div_ceil(warps).max(1);
        let mut arg_w = d_w;
        let mut arg_rows = n_rows as u32;
        let mut arg_cols = n_cols as u32;

        // Hardware dp4a Q8_1 single-token decode fast path across K/IQ4/MXFP4/legacy quantizations!
        if self.prefer_dp4a() && batch_size == 1
            && Self::supports_dp4a_cols(weight_type, n_cols)
            && let Some(xq8) = d_x_q8_1
            && let Some(dp4a_fn) = match weight_type {
                GgmlType::Q4_K => Some(self.fn_matvec_q4_k_dp4a),
                GgmlType::Q5_K => Some(self.fn_matvec_q5_k_dp4a),
                GgmlType::Q6_K => Some(self.fn_matvec_q6_k_dp4a),
                GgmlType::Q8_0 => Some(self.fn_matvec_q8_0_dp4a),
                GgmlType::Q4_0 => Some(self.fn_matvec_q4_0_dp4a),
                GgmlType::Q5_0 => Some(self.fn_matvec_q5_0_dp4a),
                GgmlType::IQ4_NL => Some(self.fn_matvec_iq4_nl_dp4a),
                GgmlType::IQ4_XS => Some(self.fn_matvec_iq4_xs_dp4a),
                GgmlType::MXFP4 => Some(self.fn_matvec_mxfp4_dp4a),
                _ => None,
            }
        {
            let mut arg_x = xq8;
            let mut arg_y = d_y;
            let mut params: [*mut c_void; 5] = [
                (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_rows as *mut u32) as *mut c_void,
                (&mut arg_cols as *mut u32) as *mut c_void,
            ];
            unsafe {
                if (self.fns.cu_launch_kernel)(
                    dp4a_fn,
                    grid_x,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel matvec dp4a failed",
                    ));
                }
            }
            return Ok(false);
        }

        let (func, needs_tables) = match weight_type {
            GgmlType::F32 => (self.fn_matvec_f32, false),
            GgmlType::F16 => (self.fn_matvec_f16, false),
            GgmlType::BF16 => (self.fn_matvec_bf16, false),
            GgmlType::Q8_0 => (self.fn_matvec_q8_0, false),
            GgmlType::Q4_0 => (self.fn_matvec_q4_0, false),
            GgmlType::Q4_1 => (self.fn_matvec_q4_1, false),
            GgmlType::Q5_0 => (self.fn_matvec_q5_0, false),
            GgmlType::Q5_1 => (self.fn_matvec_q5_1, false),
            GgmlType::Q2_K => (self.fn_matvec_q2_k, false),
            GgmlType::Q3_K => (self.fn_matvec_q3_k, false),
            GgmlType::Q4_K => (self.fn_matvec_q4_k, false),
            GgmlType::Q5_K => (self.fn_matvec_q5_k, false),
            GgmlType::Q6_K => (self.fn_matvec_q6_k, false),
            GgmlType::IQ4_NL => (self.fn_matvec_iq4_nl, false),
            GgmlType::IQ4_XS => (self.fn_matvec_iq4_xs, false),
            GgmlType::MXFP4 => (self.fn_matvec_mxfp4, false),
            GgmlType::TQ1_0 => (self.fn_matvec_tq1_0, false),
            GgmlType::TQ2_0 => (self.fn_matvec_tq2_0, false),
            GgmlType::IQ2_XXS => (self.fn_matvec_iq2_xxs, true),
            GgmlType::IQ2_XS => (self.fn_matvec_iq2_xs, true),
            GgmlType::IQ2_S => (self.fn_matvec_iq2_s, true),
            GgmlType::IQ3_XXS => (self.fn_matvec_iq3_xxs, true),
            GgmlType::IQ3_S => (self.fn_matvec_iq3_s, true),
            GgmlType::IQ1_S => (self.fn_matvec_iq1_s, true),
            GgmlType::IQ1_M => (self.fn_matvec_iq1_m, true),
            other => return Err(ComputeError::UnsupportedQuantType(other)),
        };
        let fn_b16 = match weight_type {
            GgmlType::Q4_K => Some(self.fn_matmul_q4_k_b16),
            GgmlType::Q6_K => Some(self.fn_matmul_q6_k_b16),
            _ => None,
        };
        let fn_b8 = match weight_type {
            GgmlType::Q4_K => Some(self.fn_matmul_q4_k_b8),
            GgmlType::Q6_K => Some(self.fn_matmul_q6_k_b8),
            _ => None,
        };
        let x_one_bytes = (n_cols * 4) as u64;
        let y_one_bytes = (n_rows * 4) as u64;
        let mut used_tc_x = false;

        let mut b = 0usize;
        unsafe {
            // Hardware Tensor Core batched GEMM (`cublasLt` first for arbitrary M >= 8, then WMMA m16n16k16 PTX fallback).
            // Dequantizes compact row strips (<= 32 MiB) into FP16 VRAM and executes Tensor Core GEMM
            // (~5-15x faster multi-user batched decode & prompt prefill on datacenter & consumer GPUs).
            if let Some(tc) = tc_bufs
                && batch_size >= 8
                && let Some(lt_ctx) = tc.cublaslt
                && let Some(lt) = crate::distributed::CublasLtProbe::probe()
            {
                let lt_spec: Option<(Option<CUfunction>, usize, usize, bool)> = match weight_type {
                    GgmlType::F16 => Some((None, 1, n_cols * 2, false)),
                    GgmlType::BF16 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_bf16_to_f16), 32, n_cols * 2, false))
                    }
                    GgmlType::Q4_0 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_q4_0_to_f16), 32, (n_cols / 32) * 18, false))
                    }
                    GgmlType::Q5_0 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_q5_0_to_f16), 32, (n_cols / 32) * 22, false))
                    }
                    GgmlType::IQ4_NL if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_iq4_nl_to_f16), 32, (n_cols / 32) * 18, false))
                    }
                    GgmlType::Q4_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q4_k_to_f16), 256, (n_cols / 256) * 144, false))
                    }
                    GgmlType::Q5_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q5_k_to_f16), 256, (n_cols / 256) * 176, false))
                    }
                    GgmlType::Q6_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q6_k_to_f16), 256, (n_cols / 256) * 210, false))
                    }
                    GgmlType::Q8_0 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_q8_0_to_f16), 32, (n_cols / 32) * 34, false))
                    }
                    GgmlType::Q2_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q2_k_to_f16), 256, (n_cols / 256) * 84, false))
                    }
                    GgmlType::Q3_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q3_k_to_f16), 256, (n_cols / 256) * 110, false))
                    }
                    GgmlType::IQ4_XS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq4_xs_to_f16), 256, (n_cols / 256) * 136, false))
                    }
                    GgmlType::MXFP4 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_mxfp4_to_f16), 32, (n_cols / 32) * 17, false))
                    }
                    GgmlType::IQ2_XXS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq2_xxs_to_f16), 256, (n_cols / 256) * 66, true))
                    }
                    GgmlType::IQ2_XS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq2_xs_to_f16), 256, (n_cols / 256) * 74, true))
                    }
                    GgmlType::IQ2_S if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq2_s_to_f16), 256, (n_cols / 256) * 82, true))
                    }
                    GgmlType::IQ3_XXS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq3_xxs_to_f16), 256, (n_cols / 256) * 98, true))
                    }
                    GgmlType::IQ3_S if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq3_s_to_f16), 256, (n_cols / 256) * 110, true))
                    }
                    GgmlType::IQ1_S if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq1_s_to_f16), 256, (n_cols / 256) * 50, true))
                    }
                    GgmlType::IQ1_M if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq1_m_to_f16), 256, (n_cols / 256) * 56, true))
                    }
                    _ => None,
                };
                if let Some((dequant_fn, blk_elems, src_row_bytes, dq_needs_tables)) = lt_spec {
                    let f16_row_bytes = n_cols * 2;
                    let max_strip_rows = (tc.tc_w_cap / f16_row_bytes.max(1)).min(n_rows);
                    if dequant_fn.is_none() || max_strip_rows >= 1 {
                        if !reuse_x_f16 {
                            let n_x = (batch_size * n_cols) as u32;
                            let mut a_src = d_x;
                            let mut a_dst = tc.d_tc_x_f16;
                            let mut a_nx = n_x;
                            let mut cvt_params: [*mut c_void; 3] = [
                                (&mut a_src as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_nx as *mut u32) as *mut c_void,
                            ];
                            if (self.fns.cu_launch_kernel)(
                                self.fn_f32_to_f16,
                                n_x.div_ceil(256).max(1),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                cvt_params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ) == CUDA_SUCCESS
                            {
                                used_tc_x = true;
                            }
                        } else {
                            used_tc_x = true;
                        }
                        if used_tc_x {
                            let mut lt_ok = true;
                            if let Some(dq_fn) = dequant_fn {
                                let blks_per_row = n_cols / blk_elems;
                                let mut row_start = 0usize;
                                while row_start < n_rows {
                                    let strip_rows = (n_rows - row_start).min(max_strip_rows);
                                    let total_blks = (strip_rows * blks_per_row) as u32;
                                    let mut a_dq_src = d_w + (row_start * src_row_bytes) as u64;
                                    let mut a_dq_dst = tc.d_tc_w_f16;
                                    let mut a_dq_blks = total_blks;
                                    let mut a_dq_tbl = self.d_iq_tables;
                                    let mut dq_params_3: [*mut c_void; 3] = [
                                        (&mut a_dq_src as *mut CUdeviceptr) as *mut c_void,
                                        (&mut a_dq_dst as *mut CUdeviceptr) as *mut c_void,
                                        (&mut a_dq_blks as *mut u32) as *mut c_void,
                                    ];
                                    let mut dq_params_4: [*mut c_void; 4] = [
                                        (&mut a_dq_src as *mut CUdeviceptr) as *mut c_void,
                                        (&mut a_dq_dst as *mut CUdeviceptr) as *mut c_void,
                                        (&mut a_dq_blks as *mut u32) as *mut c_void,
                                        (&mut a_dq_tbl as *mut CUdeviceptr) as *mut c_void,
                                    ];
                                    let dq_param_ptr = if dq_needs_tables {
                                        dq_params_4.as_mut_ptr()
                                    } else {
                                        dq_params_3.as_mut_ptr()
                                    };
                                    if (self.fns.cu_launch_kernel)(
                                        dq_fn,
                                        total_blks.div_ceil(4).max(1),
                                        1,
                                        1,
                                        128,
                                        1,
                                        1,
                                        0,
                                        stream,
                                        dq_param_ptr,
                                        std::ptr::null_mut(),
                                    ) != CUDA_SUCCESS
                                        || lt
                                            .gemm_f16_tn_f32_out(
                                                lt_ctx.handle,
                                                stream,
                                                tc.d_tc_w_f16,
                                                tc.d_tc_x_f16,
                                                d_y + (row_start * 4) as u64,
                                                batch_size,
                                                strip_rows,
                                                n_cols,
                                                n_rows,
                                                lt_ctx.d_ws,
                                                lt_ctx.ws_bytes,
                                            )
                                            .is_err()
                                    {
                                        lt_ok = false;
                                        break;
                                    }
                                    row_start += strip_rows;
                                }
                            } else if lt
                                .gemm_f16_tn_f32_out(
                                    lt_ctx.handle,
                                    stream,
                                    d_w,
                                    tc.d_tc_x_f16,
                                    d_y,
                                    batch_size,
                                    n_rows,
                                    n_cols,
                                    n_rows,
                                    lt_ctx.d_ws,
                                    lt_ctx.ws_bytes,
                                )
                                .is_err()
                            {
                                lt_ok = false;
                            }
                            if lt_ok {
                                self.cublaslt_gemm_launches.fetch_add(1, Ordering::Relaxed);
                                b = batch_size;
                            }
                        }
                    }
                }
            }

            if b < batch_size
                && let Some(tc) = tc_bufs
                && batch_size >= 16
                && n_rows >= 16
                && n_rows % 16 == 0
                && n_cols >= 16
                && n_cols % 16 == 0
            {
                let (d_tc_x_f16, d_tc_w_f16, tc_w_cap) =
                    (tc.d_tc_x_f16, tc.d_tc_w_f16, tc.tc_w_cap);
                let tc_min_batch = self.tc_min_batch();
                let dequant_spec: Option<(Option<CUfunction>, usize, usize, bool)> = match weight_type {
                    GgmlType::F16 => Some((None, 1, n_cols * 2, false)),
                    GgmlType::BF16 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_bf16_to_f16), 32, n_cols * 2, false))
                    }
                    GgmlType::Q4_0 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_q4_0_to_f16), 32, (n_cols / 32) * 18, false))
                    }
                    GgmlType::Q5_0 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_q5_0_to_f16), 32, (n_cols / 32) * 22, false))
                    }
                    GgmlType::IQ4_NL if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_iq4_nl_to_f16), 32, (n_cols / 32) * 18, false))
                    }
                    GgmlType::Q4_K if batch_size >= tc_min_batch && n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q4_k_to_f16), 256, (n_cols / 256) * 144, false))
                    }
                    GgmlType::Q5_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q5_k_to_f16), 256, (n_cols / 256) * 176, false))
                    }
                    GgmlType::Q6_K if batch_size >= tc_min_batch && n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q6_k_to_f16), 256, (n_cols / 256) * 210, false))
                    }
                    GgmlType::Q8_0 if batch_size >= tc_min_batch && n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_q8_0_to_f16), 32, (n_cols / 32) * 34, false))
                    }
                    GgmlType::Q2_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q2_k_to_f16), 256, (n_cols / 256) * 84, false))
                    }
                    GgmlType::Q3_K if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_q3_k_to_f16), 256, (n_cols / 256) * 110, false))
                    }
                    GgmlType::IQ4_XS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq4_xs_to_f16), 256, (n_cols / 256) * 136, false))
                    }
                    GgmlType::MXFP4 if n_cols % 32 == 0 => {
                        Some((Some(self.fn_dequant_mxfp4_to_f16), 32, (n_cols / 32) * 17, false))
                    }
                    GgmlType::IQ2_XXS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq2_xxs_to_f16), 256, (n_cols / 256) * 66, true))
                    }
                    GgmlType::IQ2_XS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq2_xs_to_f16), 256, (n_cols / 256) * 74, true))
                    }
                    GgmlType::IQ2_S if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq2_s_to_f16), 256, (n_cols / 256) * 82, true))
                    }
                    GgmlType::IQ3_XXS if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq3_xxs_to_f16), 256, (n_cols / 256) * 98, true))
                    }
                    GgmlType::IQ3_S if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq3_s_to_f16), 256, (n_cols / 256) * 110, true))
                    }
                    GgmlType::IQ1_S if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq1_s_to_f16), 256, (n_cols / 256) * 50, true))
                    }
                    GgmlType::IQ1_M if n_cols % 256 == 0 => {
                        Some((Some(self.fn_dequant_iq1_m_to_f16), 256, (n_cols / 256) * 56, true))
                    }
                    _ => None,
                };
                if let Some((dequant_fn, blk_elems, src_row_bytes, dq_needs_tables)) = dequant_spec {
                    let m_aligned = batch_size & !15;
                    let f16_row_bytes = n_cols * 2;
                    let max_strip_rows = ((tc_w_cap / f16_row_bytes.max(1)) & !15).min(n_rows);
                    if dequant_fn.is_none() || max_strip_rows >= 16 {
                        used_tc_x = true;
                        // Convert X[0..m_aligned, K] F32 -> F16 once (skipped if already converted for sibling projection).
                        if !reuse_x_f16 {
                            let n_x = (m_aligned * n_cols) as u32;
                            let mut a_src = d_x;
                            let mut a_dst = d_tc_x_f16;
                            let mut a_nx = n_x;
                            let mut cvt_params: [*mut c_void; 3] = [
                                (&mut a_src as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_nx as *mut u32) as *mut c_void,
                            ];
                            if (self.fns.cu_launch_kernel)(
                                self.fn_f32_to_f16,
                                n_x.div_ceil(256).max(1),
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                cvt_params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ) != CUDA_SUCCESS
                            {
                                return Err(ComputeError::InvalidConfig(
                                    "CUDA cuLaunchKernel f32_to_f16 (TC prefill) failed",
                                ));
                            }
                        }

                        if let Some(dq_fn) = dequant_fn {
                            let blks_per_row = n_cols / blk_elems;
                            let mut row_start = 0usize;
                            while row_start < n_rows {
                                let strip_rows = (n_rows - row_start).min(max_strip_rows);
                                let total_blks = (strip_rows * blks_per_row) as u32;
                                let mut a_dq_src = d_w + (row_start * src_row_bytes) as u64;
                                let mut a_dq_dst = d_tc_w_f16;
                                let mut a_dq_blks = total_blks;
                                let mut a_dq_tbl = self.d_iq_tables;
                                let mut dq_params_3: [*mut c_void; 3] = [
                                    (&mut a_dq_src as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_dq_dst as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_dq_blks as *mut u32) as *mut c_void,
                                ];
                                let mut dq_params_4: [*mut c_void; 4] = [
                                    (&mut a_dq_src as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_dq_dst as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_dq_blks as *mut u32) as *mut c_void,
                                    (&mut a_dq_tbl as *mut CUdeviceptr) as *mut c_void,
                                ];
                                let dq_param_ptr = if dq_needs_tables {
                                    dq_params_4.as_mut_ptr()
                                } else {
                                    dq_params_3.as_mut_ptr()
                                };
                                if (self.fns.cu_launch_kernel)(
                                    dq_fn,
                                    total_blks.div_ceil(4).max(1),
                                    1,
                                    1,
                                    128,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    dq_param_ptr,
                                    std::ptr::null_mut(),
                                ) != CUDA_SUCCESS
                                {
                                    return Err(ComputeError::InvalidConfig(
                                        "CUDA cuLaunchKernel dequant_to_f16 failed",
                                    ));
                                }

                                let mut a_gx = d_tc_x_f16;
                                let mut a_gw = d_tc_w_f16;
                                let mut a_gy = d_y + (row_start * 4) as u64;
                                let mut a_gm = m_aligned as u32;
                                let mut a_gn = strip_rows as u32;
                                let mut a_gk = n_cols as u32;
                                let mut a_gldy = n_rows as u32;
                                let mut gemm_params: [*mut c_void; 7] = [
                                    (&mut a_gx as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_gw as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_gy as *mut CUdeviceptr) as *mut c_void,
                                    (&mut a_gm as *mut u32) as *mut c_void,
                                    (&mut a_gn as *mut u32) as *mut c_void,
                                    (&mut a_gk as *mut u32) as *mut c_void,
                                    (&mut a_gldy as *mut u32) as *mut c_void,
                                ];
                                let (gemm_fn, gx, gy, bx) = if n_cols % 32 == 0 {
                                    (
                                        if self.use_tc_fp16_acc && n_cols <= 4096 {
                                            self.fn_tc_gemm_f16_acc_smem
                                        } else {
                                            self.fn_tc_gemm_f16_smem
                                        },
                                        (strip_rows as u32).div_ceil(128).max(1),
                                        (m_aligned as u32).div_ceil(64).max(1),
                                        256u32,
                                    )
                                } else {
                                    (
                                        self.fn_tc_gemm_f16,
                                        (strip_rows as u32).div_ceil(64).max(1),
                                        (m_aligned as u32).div_ceil(64).max(1),
                                        128u32,
                                    )
                                };
                                if (self.fns.cu_launch_kernel)(
                                    gemm_fn,
                                    gx,
                                    gy,
                                    1,
                                    bx,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    gemm_params.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ) != CUDA_SUCCESS
                                {
                                    return Err(ComputeError::InvalidConfig(
                                        "CUDA cuLaunchKernel tc_gemm_f16 (quantized strip) failed",
                                    ));
                                }
                                row_start += strip_rows;
                            }
                        } else {
                            let mut a_gx = d_tc_x_f16;
                            let mut a_gw = d_w;
                            let mut a_gy = d_y;
                            let mut a_gm = m_aligned as u32;
                            let mut a_gn = n_rows as u32;
                            let mut a_gk = n_cols as u32;
                            let mut a_gldy = n_rows as u32;
                            let mut gemm_params: [*mut c_void; 7] = [
                                (&mut a_gx as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_gw as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_gy as *mut CUdeviceptr) as *mut c_void,
                                (&mut a_gm as *mut u32) as *mut c_void,
                                (&mut a_gn as *mut u32) as *mut c_void,
                                (&mut a_gk as *mut u32) as *mut c_void,
                                (&mut a_gldy as *mut u32) as *mut c_void,
                            ];
                            let (gemm_fn, gx, gy, bx) = if n_cols % 32 == 0 {
                                (
                                    if self.use_tc_fp16_acc && n_cols <= 4096 {
                                        self.fn_tc_gemm_f16_acc_smem
                                    } else {
                                        self.fn_tc_gemm_f16_smem
                                    },
                                    (n_rows as u32).div_ceil(128).max(1),
                                    (m_aligned as u32).div_ceil(64).max(1),
                                    256u32,
                                )
                            } else {
                                (
                                    self.fn_tc_gemm_f16,
                                    (n_rows as u32).div_ceil(64).max(1),
                                    (m_aligned as u32).div_ceil(64).max(1),
                                    128u32,
                                )
                            };
                            if (self.fns.cu_launch_kernel)(
                                gemm_fn,
                                gx,
                                gy,
                                1,
                                bx,
                                1,
                                1,
                                0,
                                stream,
                                gemm_params.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ) != CUDA_SUCCESS
                            {
                                return Err(ComputeError::InvalidConfig(
                                    "CUDA cuLaunchKernel tc_gemm_f16 (f16) failed",
                                ));
                            }
                        }
                        b = m_aligned;
                    }
                }
            }
            if let Some(func_b16) = fn_b16 {
                while b + 16 <= batch_size {
                    let mut arg_x = d_x + (b as u64) * x_one_bytes;
                    let mut arg_y = d_y + (b as u64) * y_one_bytes;
                    let mut params: [*mut c_void; 5] = [
                        (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_rows as *mut u32) as *mut c_void,
                        (&mut arg_cols as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        func_b16,
                        grid_x,
                        1,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig(
                            "CUDA cuLaunchKernel resident matmul_b16 failed",
                        ));
                    }
                    b += 16;
                }
            }
            if let Some(func_b8) = fn_b8 {
                while b + 8 <= batch_size {
                    let mut arg_x = d_x + (b as u64) * x_one_bytes;
                    let mut arg_y = d_y + (b as u64) * y_one_bytes;
                    let mut params: [*mut c_void; 5] = [
                        (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_rows as *mut u32) as *mut c_void,
                        (&mut arg_cols as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        func_b8,
                        grid_x,
                        1,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig(
                            "CUDA cuLaunchKernel resident matmul_b8 failed",
                        ));
                    }
                    b += 8;
                }
            }
            while b < batch_size {
                let mut arg_x = d_x + (b as u64) * x_one_bytes;
                let mut arg_y = d_y + (b as u64) * y_one_bytes;
                let mut arg_tables = self.d_iq_tables;
                let mut params5: [*mut c_void; 5] = [
                    (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                    (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                    (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                    (&mut arg_rows as *mut u32) as *mut c_void,
                    (&mut arg_cols as *mut u32) as *mut c_void,
                ];
                let mut params6: [*mut c_void; 6] = [
                    (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                    (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                    (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                    (&mut arg_rows as *mut u32) as *mut c_void,
                    (&mut arg_cols as *mut u32) as *mut c_void,
                    (&mut arg_tables as *mut CUdeviceptr) as *mut c_void,
                ];
                let param_ptr = if needs_tables {
                    params6.as_mut_ptr()
                } else {
                    params5.as_mut_ptr()
                };
                if (self.fns.cu_launch_kernel)(
                    func,
                    grid_x,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    stream,
                    param_ptr,
                    std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuLaunchKernel resident matvec failed",
                    ));
                }
                b += 1;
            }
        }
        Ok(used_tc_x)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_rmsnorm(
        &self,
        stream: CUstream,
        d_out: CUdeviceptr,
        d_x: CUdeviceptr,
        d_w: CUdeviceptr,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut a_out = d_out;
        let mut a_x = d_x;
        let mut a_w = d_w;
        let mut a_rows = rows as u32;
        let mut a_dim = dim as u32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 6] = [
            (&mut a_out as *mut CUdeviceptr) as *mut c_void,
            (&mut a_x as *mut CUdeviceptr) as *mut c_void,
            (&mut a_w as *mut CUdeviceptr) as *mut c_void,
            (&mut a_rows as *mut u32) as *mut c_void,
            (&mut a_dim as *mut u32) as *mut c_void,
            (&mut a_eps as *mut f32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_rmsnorm_f32,
                rows as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel rmsnorm_f32 failed",
                ));
            }
        }
        Ok(())
    }

    unsafe fn launch_rmsnorm_heads(
        &self,
        stream: CUstream,
        d_x: CUdeviceptr,
        d_w: CUdeviceptr,
        total_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut a_x = d_x;
        let mut a_w = d_w;
        let mut a_th = total_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 5] = [
            (&mut a_x as *mut CUdeviceptr) as *mut c_void,
            (&mut a_w as *mut CUdeviceptr) as *mut c_void,
            (&mut a_th as *mut u32) as *mut c_void,
            (&mut a_hd as *mut u32) as *mut c_void,
            (&mut a_eps as *mut f32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_rmsnorm_heads_f32,
                total_heads as u32,
                1,
                1,
                32,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel rmsnorm_heads_f32 failed",
                ));
            }
        }
        Ok(())
    }

    /// Dispatches QK-Norm either across the full concatenated head vector (`weight_len == n_heads * head_dim`,
    /// e.g. OLMoE/OLMo2/Cohere) or per-head (`weight_len == head_dim`, e.g. Qwen3/3.5/Gemma3/4), matching CPU
    /// `ops::rms_norm_heads_inplace`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_qk_norm(
        &self,
        stream: CUstream,
        d_vec: CUdeviceptr,
        d_w: CUdeviceptr,
        weight_len: usize,
        batch_size: usize,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let total_dim = n_heads.saturating_mul(head_dim);
        if weight_len == total_dim && weight_len != head_dim {
            unsafe { self.launch_rmsnorm(stream, d_vec, d_vec, d_w, batch_size, total_dim, eps) }
        } else {
            unsafe {
                self.launch_rmsnorm_heads(
                    stream,
                    d_vec,
                    d_w,
                    batch_size.saturating_mul(n_heads),
                    head_dim,
                    eps,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_rope(
        &self,
        stream: CUstream,
        d_x: CUdeviceptr,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        half_rope: usize,
        start_pos: usize,
        inv_freq_scale: f32,
        inv_dim_log2_base: f32,
        is_neox: u32,
    ) -> Result<()> {
        let mut a_x = d_x;
        let mut a_rows = rows as u32;
        let mut a_nh = n_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut a_hr = half_rope as u32;
        let mut a_sp = start_pos as u32;
        let mut a_is = inv_freq_scale;
        let mut a_id = inv_dim_log2_base;
        let mut a_neox = is_neox;
        let mut params: [*mut c_void; 9] = [
            (&mut a_x as *mut CUdeviceptr) as *mut c_void,
            (&mut a_rows as *mut u32) as *mut c_void,
            (&mut a_nh as *mut u32) as *mut c_void,
            (&mut a_hd as *mut u32) as *mut c_void,
            (&mut a_hr as *mut u32) as *mut c_void,
            (&mut a_sp as *mut u32) as *mut c_void,
            (&mut a_is as *mut f32) as *mut c_void,
            (&mut a_id as *mut f32) as *mut c_void,
            (&mut a_neox as *mut u32) as *mut c_void,
        ];
        let block_x = (half_rope as u32).next_multiple_of(32).max(32);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_rope_f32,
                (rows * n_heads) as u32,
                1,
                1,
                block_x,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel rope_f32 failed",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_rope_dpos(
        &self,
        stream: CUstream,
        d_x: CUdeviceptr,
        n_heads: usize,
        head_dim: usize,
        half_rope: usize,
        d_pos: CUdeviceptr,
        inv_freq_scale: f32,
        inv_dim_log2_base: f32,
        is_neox: u32,
    ) -> Result<()> {
        let mut a_x = d_x;
        let mut a_nh = n_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut a_hr = half_rope as u32;
        let mut a_dpos = d_pos;
        let mut a_is = inv_freq_scale;
        let mut a_id = inv_dim_log2_base;
        let mut a_neox = is_neox;
        let mut params: [*mut c_void; 8] = [
            (&mut a_x as *mut CUdeviceptr) as *mut c_void,
            (&mut a_nh as *mut u32) as *mut c_void,
            (&mut a_hd as *mut u32) as *mut c_void,
            (&mut a_hr as *mut u32) as *mut c_void,
            (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
            (&mut a_is as *mut f32) as *mut c_void,
            (&mut a_id as *mut f32) as *mut c_void,
            (&mut a_neox as *mut u32) as *mut c_void,
        ];
        let block_x = (half_rope as u32).next_multiple_of(32).max(32);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_rope_f32_dpos,
                n_heads as u32,
                1,
                1,
                block_x,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel rope_f32_dpos failed",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_rmsnorm_q8_1(
        &self,
        stream: CUstream,
        d_normed: CUdeviceptr,
        d_x: CUdeviceptr,
        d_w: CUdeviceptr,
        d_q8_out: CUdeviceptr,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut a_out = d_normed;
        let mut a_x = d_x;
        let mut a_w = d_w;
        let mut a_q8 = d_q8_out;
        let mut a_dim = dim as u32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 6] = [
            (&mut a_out as *mut CUdeviceptr) as *mut c_void,
            (&mut a_x as *mut CUdeviceptr) as *mut c_void,
            (&mut a_w as *mut CUdeviceptr) as *mut c_void,
            (&mut a_q8 as *mut CUdeviceptr) as *mut c_void,
            (&mut a_dim as *mut u32) as *mut c_void,
            (&mut a_eps as *mut f32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_rmsnorm_q8_1_f32,
                1, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel rmsnorm_q8_1 failed"));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_add_rmsnorm_q8_1(
        &self,
        stream: CUstream,
        d_hidden: CUdeviceptr,
        d_resid: CUdeviceptr,
        d_w: CUdeviceptr,
        d_normed: CUdeviceptr,
        d_q8_out: CUdeviceptr,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut a_hid = d_hidden;
        let mut a_res = d_resid;
        let mut a_w = d_w;
        let mut a_out = d_normed;
        let mut a_q8 = d_q8_out;
        let mut a_dim = dim as u32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 7] = [
            (&mut a_hid as *mut CUdeviceptr) as *mut c_void,
            (&mut a_res as *mut CUdeviceptr) as *mut c_void,
            (&mut a_w as *mut CUdeviceptr) as *mut c_void,
            (&mut a_out as *mut CUdeviceptr) as *mut c_void,
            (&mut a_q8 as *mut CUdeviceptr) as *mut c_void,
            (&mut a_dim as *mut u32) as *mut c_void,
            (&mut a_eps as *mut f32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_add_rmsnorm_q8_1_f32,
                1, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel add_rmsnorm_q8_1 failed"));
            }
        }
        Ok(())
    }

    unsafe fn launch_swiglu_q8_1(
        &self,
        stream: CUstream,
        d_gate: CUdeviceptr,
        d_up: CUdeviceptr,
        d_q8_out: CUdeviceptr,
        dim: usize,
    ) -> Result<()> {
        let n_blocks = (dim / 32) as u32;
        if n_blocks == 0 {
            return Ok(());
        }
        let mut a_g = d_gate;
        let mut a_u = d_up;
        let mut a_q8 = d_q8_out;
        let mut a_nb = n_blocks;
        let mut params: [*mut c_void; 4] = [
            (&mut a_g as *mut CUdeviceptr) as *mut c_void,
            (&mut a_u as *mut CUdeviceptr) as *mut c_void,
            (&mut a_q8 as *mut CUdeviceptr) as *mut c_void,
            (&mut a_nb as *mut u32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_swiglu_q8_1_f32,
                n_blocks.div_ceil(4).max(1), 1, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel swiglu_q8_1 failed"));
            }
        }
        Ok(())
    }

    unsafe fn launch_argmax_f32(
        &self,
        stream: CUstream,
        d_logits: CUdeviceptr,
        vocab_size: usize,
        d_part_val: CUdeviceptr,
        d_part_idx: CUdeviceptr,
        d_out_tok: CUdeviceptr,
    ) -> Result<()> {
        let n_parts = 128u32;
        let mut a_log = d_logits;
        let mut a_pv = d_part_val;
        let mut a_pi = d_part_idx;
        let mut a_n = vocab_size as u32;
        let mut p1: [*mut c_void; 4] = [
            (&mut a_log as *mut CUdeviceptr) as *mut c_void,
            (&mut a_pv as *mut CUdeviceptr) as *mut c_void,
            (&mut a_pi as *mut CUdeviceptr) as *mut c_void,
            (&mut a_n as *mut u32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_argmax_f32_stage1,
                n_parts, 1, 1, 256, 1, 1, 0, stream, p1.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel argmax stage1 failed"));
            }
            let mut a_out = d_out_tok;
            let mut a_np = n_parts;
            let mut p2: [*mut c_void; 4] = [
                (&mut a_pv as *mut CUdeviceptr) as *mut c_void,
                (&mut a_pi as *mut CUdeviceptr) as *mut c_void,
                (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                (&mut a_np as *mut u32) as *mut c_void,
            ];
            if (self.fns.cu_launch_kernel)(
                self.fn_argmax_f32_stage2,
                1, 1, 1, 128, 1, 1, 0, stream, p2.as_mut_ptr(), std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel argmax stage2 failed"));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_kv_append_dpos(
        &self,
        stream: CUstream,
        kv_mode: GpuKvMode,
        kv_k: CUdeviceptr,
        kv_ks: CUdeviceptr,
        kv_v: CUdeviceptr,
        kv_vs: CUdeviceptr,
        d_k: CUdeviceptr,
        d_v: CUdeviceptr,
        kv_dim: usize,
        d_pos: CUdeviceptr,
    ) -> Result<()> {
        unsafe {
            match kv_mode {
                GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                    let mut a_kq = kv_k;
                    let mut a_ks = kv_ks;
                    let mut a_vq = kv_v;
                    let mut a_vs = kv_vs;
                    let mut a_ki = d_k;
                    let mut a_vi = d_v;
                    let mut a_kvd = kv_dim as u32;
                    let mut a_dpos = d_pos;
                    let mut a_wht = kv_mode.apply_wht_u32();
                    let mut params: [*mut c_void; 9] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kvd as *mut u32) as *mut c_void,
                        (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_wht as *mut u32) as *mut c_void,
                    ];
                    let grid_x = ((kv_dim / 32) as u32).max(1);
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_q4_dpos,
                        grid_x, 1, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel kv_append_q4_dpos failed"));
                    }
                }
                GpuKvMode::Q8_0 => {
                    let mut a_kq = kv_k;
                    let mut a_ks = kv_ks;
                    let mut a_vq = kv_v;
                    let mut a_vs = kv_vs;
                    let mut a_ki = d_k;
                    let mut a_vi = d_v;
                    let mut a_kvd = kv_dim as u32;
                    let mut a_dpos = d_pos;
                    let mut params: [*mut c_void; 8] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kvd as *mut u32) as *mut c_void,
                        (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                    ];
                    let grid_x = ((kv_dim / 32) as u32).max(1);
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_q8_dpos,
                        grid_x, 1, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel kv_append_q8_dpos failed"));
                    }
                }
                GpuKvMode::F16 => {
                    let mut a_kc = kv_k;
                    let mut a_vc = kv_v;
                    let mut a_ki = d_k;
                    let mut a_vi = d_v;
                    let mut a_kvd = kv_dim as u32;
                    let mut a_dpos = d_pos;
                    let mut params: [*mut c_void; 6] = [
                        (&mut a_kc as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vc as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kvd as *mut u32) as *mut c_void,
                        (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                    ];
                    let grid_x = (kv_dim as u32).div_ceil(256).max(1);
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_f16_dpos,
                        grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel kv_append_f16_dpos failed"));
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_flash_attn_decode_dpos(
        &self,
        stream: CUstream,
        kv_mode: GpuKvMode,
        d_q: CUdeviceptr,
        kv_k: CUdeviceptr,
        kv_ks: CUdeviceptr,
        kv_v: CUdeviceptr,
        kv_vs: CUdeviceptr,
        d_attn_out: CUdeviceptr,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_pos: CUdeviceptr,
        d_fa_partial: CUdeviceptr,
    ) -> Result<()> {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        unsafe {
            if d_fa_partial != 0 {
                match kv_mode {
                    GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                        let mut a_q = d_q;
                        let mut a_kq = kv_k;
                        let mut a_ks = kv_ks;
                        let mut a_vq = kv_v;
                        let mut a_vs = kv_vs;
                        let mut a_part = d_fa_partial;
                        let mut a_nh = n_heads as u32;
                        let mut a_nkv = n_kv_heads as u32;
                        let mut a_hd = head_dim as u32;
                        let mut a_dpos = d_pos;
                        let mut a_sc = scale;
                        let mut a_wht = kv_mode.apply_wht_u32();
                        let mut params: [*mut c_void; 12] = [
                            (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_part as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_nh as *mut u32) as *mut c_void,
                            (&mut a_nkv as *mut u32) as *mut c_void,
                            (&mut a_hd as *mut u32) as *mut c_void,
                            (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_sc as *mut f32) as *mut c_void,
                            (&mut a_wht as *mut u32) as *mut c_void,
                        ];
                        if (self.fns.cu_launch_kernel)(
                            self.fn_flash_attn_q4_decode_split_dpos,
                            n_heads as u32, 4, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                        ) != CUDA_SUCCESS
                        {
                            return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_q4_decode_split_dpos failed"));
                        }
                    }
                    GpuKvMode::Q8_0 => {
                        let mut a_q = d_q;
                        let mut a_kq = kv_k;
                        let mut a_ks = kv_ks;
                        let mut a_vq = kv_v;
                        let mut a_vs = kv_vs;
                        let mut a_part = d_fa_partial;
                        let mut a_nh = n_heads as u32;
                        let mut a_nkv = n_kv_heads as u32;
                        let mut a_hd = head_dim as u32;
                        let mut a_dpos = d_pos;
                        let mut a_sc = scale;
                        let mut params: [*mut c_void; 11] = [
                            (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_part as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_nh as *mut u32) as *mut c_void,
                            (&mut a_nkv as *mut u32) as *mut c_void,
                            (&mut a_hd as *mut u32) as *mut c_void,
                            (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_sc as *mut f32) as *mut c_void,
                        ];
                        if (self.fns.cu_launch_kernel)(
                            self.fn_flash_attn_q8_decode_split_dpos,
                            n_heads as u32, 4, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                        ) != CUDA_SUCCESS
                        {
                            return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_q8_decode_split_dpos failed"));
                        }
                    }
                    GpuKvMode::F16 => {
                        let mut a_q = d_q;
                        let mut a_k = kv_k;
                        let mut a_v = kv_v;
                        let mut a_part = d_fa_partial;
                        let mut a_nh = n_heads as u32;
                        let mut a_nkv = n_kv_heads as u32;
                        let mut a_hd = head_dim as u32;
                        let mut a_dpos = d_pos;
                        let mut a_sc = scale;
                        let mut params: [*mut c_void; 9] = [
                            (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_k as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_v as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_part as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_nh as *mut u32) as *mut c_void,
                            (&mut a_nkv as *mut u32) as *mut c_void,
                            (&mut a_hd as *mut u32) as *mut c_void,
                            (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                            (&mut a_sc as *mut f32) as *mut c_void,
                        ];
                        if (self.fns.cu_launch_kernel)(
                            self.fn_flash_attn_f16_decode_split_dpos,
                            n_heads as u32, 4, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                        ) != CUDA_SUCCESS
                        {
                            return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_f16_decode_split_dpos failed"));
                        }
                    }
                }
                let mut a_part = d_fa_partial;
                let mut a_out = d_attn_out;
                let mut a_nh = n_heads as u32;
                let mut a_hd = head_dim as u32;
                let mut a_wht = kv_mode.apply_wht_u32();
                if a_wht != 0 {
                    let mut red_params: [*mut c_void; 5] = [
                        (&mut a_part as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_wht as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_flash_attn_decode_reduce_wht,
                        n_heads as u32, 1, 1, 32, 1, 1, 0, stream, red_params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_decode_reduce_wht failed"));
                    }
                } else {
                    let mut red_params: [*mut c_void; 4] = [
                        (&mut a_part as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_flash_attn_decode_reduce,
                        n_heads as u32, 1, 1, 32, 1, 1, 0, stream, red_params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_decode_reduce failed"));
                    }
                }
                return Ok(());
            }
            if kv_mode == GpuKvMode::Q8_0 {
                let mut a_q = d_q;
                let mut a_kq = kv_k;
                let mut a_ks = kv_ks;
                let mut a_vq = kv_v;
                let mut a_vs = kv_vs;
                let mut a_out = d_attn_out;
                let mut a_nh = n_heads as u32;
                let mut a_nkv = n_kv_heads as u32;
                let mut a_hd = head_dim as u32;
                let mut a_dpos = d_pos;
                let mut a_sc = scale;
                let mut params: [*mut c_void; 11] = [
                    (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_nh as *mut u32) as *mut c_void,
                    (&mut a_nkv as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                    (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_sc as *mut f32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_flash_attn_q8_decode_dpos,
                    n_heads as u32, 1, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_q8_decode_dpos failed"));
                }
            } else if kv_mode == GpuKvMode::F16 {
                let mut a_q = d_q;
                let mut a_k = kv_k;
                let mut a_v = kv_v;
                let mut a_out = d_attn_out;
                let mut a_nh = n_heads as u32;
                let mut a_nkv = n_kv_heads as u32;
                let mut a_hd = head_dim as u32;
                let mut a_dpos = d_pos;
                let mut a_sc = scale;
                let mut params: [*mut c_void; 9] = [
                    (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_k as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_v as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_nh as *mut u32) as *mut c_void,
                    (&mut a_nkv as *mut u32) as *mut c_void,
                    (&mut a_hd as *mut u32) as *mut c_void,
                    (&mut a_dpos as *mut CUdeviceptr) as *mut c_void,
                    (&mut a_sc as *mut f32) as *mut c_void,
                ];
                if (self.fns.cu_launch_kernel)(
                    self.fn_flash_attn_f16_decode_dpos,
                    n_heads as u32, 1, 1, 128, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_f16_decode_dpos failed"));
                }
            } else {
                return Err(ComputeError::InvalidConfig(
                    "Q4_0/TurboQuant decode requires non-zero d_fa_partial buffer",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_kv_append_batch_mode(
        &self,
        stream: CUstream,
        kv_mode: GpuKvMode,
        kv_k: CUdeviceptr,
        kv_ks: CUdeviceptr,
        kv_v: CUdeviceptr,
        kv_vs: CUdeviceptr,
        d_k: CUdeviceptr,
        d_v: CUdeviceptr,
        kv_dim: usize,
        start_pos: usize,
        batch_size: usize,
    ) -> Result<()> {
        unsafe {
            match kv_mode {
                GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                    let mut a_kq = kv_k;
                    let mut a_ks = kv_ks;
                    let mut a_vq = kv_v;
                    let mut a_vs = kv_vs;
                    let mut a_ki = d_k;
                    let mut a_vi = d_v;
                    let mut a_kv_dim = kv_dim as u32;
                    let mut a_start_pos = start_pos as u32;
                    let mut a_batch = batch_size as u32;
                    let mut a_wht = kv_mode.apply_wht_u32();
                    let mut params: [*mut c_void; 10] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kv_dim as *mut u32) as *mut c_void,
                        (&mut a_start_pos as *mut u32) as *mut c_void,
                        (&mut a_batch as *mut u32) as *mut c_void,
                        (&mut a_wht as *mut u32) as *mut c_void,
                    ];
                    let grid_x = ((batch_size * (kv_dim / 32)) as u32).max(1);
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_q4_batch,
                        grid_x, 1, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel kv_append_q4_batch failed"));
                    }
                }
                GpuKvMode::Q8_0 => {
                    let mut a_kq = kv_k;
                    let mut a_ks = kv_ks;
                    let mut a_vq = kv_v;
                    let mut a_vs = kv_vs;
                    let mut a_ki = d_k;
                    let mut a_vi = d_v;
                    let mut a_kv_dim = kv_dim as u32;
                    let mut a_start_pos = start_pos as u32;
                    let mut a_batch = batch_size as u32;
                    let mut params: [*mut c_void; 9] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kv_dim as *mut u32) as *mut c_void,
                        (&mut a_start_pos as *mut u32) as *mut c_void,
                        (&mut a_batch as *mut u32) as *mut c_void,
                    ];
                    let grid_x = ((batch_size * (kv_dim / 32)) as u32).max(1);
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_q8,
                        grid_x, 1, 1, 32, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel kv_append_q8 failed"));
                    }
                }
                GpuKvMode::F16 => {
                    let mut a_kc = kv_k;
                    let mut a_vc = kv_v;
                    let mut a_ki = d_k;
                    let mut a_vi = d_v;
                    let mut a_kv_dim = kv_dim as u32;
                    let mut a_start_pos = start_pos as u32;
                    let mut a_batch = batch_size as u32;
                    let mut params: [*mut c_void; 7] = [
                        (&mut a_kc as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vc as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kv_dim as *mut u32) as *mut c_void,
                        (&mut a_start_pos as *mut u32) as *mut c_void,
                        (&mut a_batch as *mut u32) as *mut c_void,
                    ];
                    let grid_x = ((batch_size * kv_dim) as u32).div_ceil(256).max(1);
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_f16,
                        grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel kv_append_f16 failed"));
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_flash_attn_batch_mode(
        &self,
        stream: CUstream,
        kv_mode: GpuKvMode,
        d_q: CUdeviceptr,
        kv_k: CUdeviceptr,
        kv_ks: CUdeviceptr,
        kv_v: CUdeviceptr,
        kv_vs: CUdeviceptr,
        d_attn_out: CUdeviceptr,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        batch_size: usize,
    ) -> Result<()> {
        let mut a_q = d_q;
        let mut a_kq = kv_k;
        let mut a_ks = kv_ks;
        let mut a_vq = kv_v;
        let mut a_vs = kv_vs;
        let mut a_out = d_attn_out;
        let mut a_nh = n_heads as u32;
        let mut a_nkv = n_kv_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut a_start = start_pos as u32;
        let mut a_batch = batch_size as u32;
        let mut a_scale = 1.0f32 / (head_dim as f32).sqrt();
        unsafe {
            match kv_mode {
                GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                    let mut a_wht = kv_mode.apply_wht_u32();
                    let mut params: [*mut c_void; 13] = [
                        (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_nkv as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_start as *mut u32) as *mut c_void,
                        (&mut a_batch as *mut u32) as *mut c_void,
                        (&mut a_scale as *mut f32) as *mut c_void,
                        (&mut a_wht as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_flash_attn_q4_batch,
                        n_heads as u32, batch_size as u32, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_q4_batch failed"));
                    }
                }
                GpuKvMode::Q8_0 => {
                    let mut params: [*mut c_void; 12] = [
                        (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_nkv as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_start as *mut u32) as *mut c_void,
                        (&mut a_batch as *mut u32) as *mut c_void,
                        (&mut a_scale as *mut f32) as *mut c_void,
                    ];
                    let use_tc_fa_q8 =
                        batch_size >= 16 && (32..=128).contains(&head_dim) && head_dim % 32 == 0;
                    let (fa_fn, fa_gx, fa_gy, fa_bx) = if use_tc_fa_q8 {
                        (
                            self.fn_flash_attn_prefill_tc_q8,
                            n_heads as u32,
                            (batch_size as u32).div_ceil(16).max(1),
                            128u32,
                        )
                    } else {
                        (self.fn_flash_attn_q8_batch, n_heads as u32, batch_size as u32, 256u32)
                    };
                    if (self.fns.cu_launch_kernel)(
                        fa_fn, fa_gx, fa_gy, 1, fa_bx, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_q8_batch failed"));
                    }
                }
                GpuKvMode::F16 => {
                    let mut params: [*mut c_void; 10] = [
                        (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_nkv as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_start as *mut u32) as *mut c_void,
                        (&mut a_batch as *mut u32) as *mut c_void,
                        (&mut a_scale as *mut f32) as *mut c_void,
                    ];
                    let use_tc_fa_f16 =
                        batch_size >= 16 && (16..=128).contains(&head_dim) && head_dim % 16 == 0;
                    let (fa_fn, fa_gx, fa_gy, fa_bx) = if use_tc_fa_f16 {
                        (
                            self.fn_flash_attn_prefill_tc_f16,
                            n_heads as u32,
                            (batch_size as u32).div_ceil(16).max(1),
                            128u32,
                        )
                    } else {
                        (self.fn_flash_attn_f16_batch, n_heads as u32, batch_size as u32, 256u32)
                    };
                    if (self.fns.cu_launch_kernel)(
                        fa_fn, fa_gx, fa_gy, 1, fa_bx, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel flash_attn_f16_batch failed"));
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_kv_append_paged_mode(
        &self,
        stream: CUstream,
        kv_mode: GpuKvMode,
        kv_k_base: CUdeviceptr,
        kv_ks_base: CUdeviceptr,
        kv_v_base: CUdeviceptr,
        kv_vs_base: CUdeviceptr,
        d_k_s: CUdeviceptr,
        d_v_s: CUdeviceptr,
        d_bt: CUdeviceptr,
        kv_dim: usize,
        start_pos: usize,
        cb: usize,
    ) -> Result<()> {
        let mut a_kq = kv_k_base;
        let mut a_ks = kv_ks_base;
        let mut a_vq = kv_v_base;
        let mut a_vs = kv_vs_base;
        let mut a_ki = d_k_s;
        let mut a_vi = d_v_s;
        let mut a_bt = d_bt;
        let mut a_kvd = kv_dim as u32;
        let mut a_pos = start_pos as u32;
        let mut a_cb = cb as u32;
        unsafe {
            match kv_mode {
                GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                    let mut a_wht = kv_mode.apply_wht_u32();
                    let mut kv_p: [*mut c_void; 11] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kvd as *mut u32) as *mut c_void,
                        (&mut a_pos as *mut u32) as *mut c_void,
                        (&mut a_cb as *mut u32) as *mut c_void,
                        (&mut a_wht as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_q4_paged,
                        ((cb * (kv_dim / 32)) as u32).max(1), 1, 1, 32, 1, 1, 0, stream, kv_p.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA kv_append_q4_paged failed"));
                    }
                }
                GpuKvMode::Q8_0 => {
                    let mut kv_p: [*mut c_void; 10] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kvd as *mut u32) as *mut c_void,
                        (&mut a_pos as *mut u32) as *mut c_void,
                        (&mut a_cb as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_q8_paged,
                        ((cb * (kv_dim / 32)) as u32).max(1), 1, 1, 32, 1, 1, 0, stream, kv_p.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA kv_append_q8_paged failed"));
                    }
                }
                GpuKvMode::F16 => {
                    let mut kv_p: [*mut c_void; 8] = [
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ki as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vi as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kvd as *mut u32) as *mut c_void,
                        (&mut a_pos as *mut u32) as *mut c_void,
                        (&mut a_cb as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_kv_append_f16_paged,
                        ((cb * kv_dim) as u32).div_ceil(256).max(1), 1, 1, 256, 1, 1, 0, stream, kv_p.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA kv_append_f16_paged failed"));
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_flash_attn_paged_mode(
        &self,
        stream: CUstream,
        kv_mode: GpuKvMode,
        d_q_s: CUdeviceptr,
        kv_k_base: CUdeviceptr,
        kv_ks_base: CUdeviceptr,
        kv_v_base: CUdeviceptr,
        kv_vs_base: CUdeviceptr,
        d_ao_s: CUdeviceptr,
        d_bt: CUdeviceptr,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        cb: usize,
        scale: f32,
    ) -> Result<()> {
        let mut a_q = d_q_s;
        let mut a_kq = kv_k_base;
        let mut a_ks = kv_ks_base;
        let mut a_vq = kv_v_base;
        let mut a_vs = kv_vs_base;
        let mut a_out = d_ao_s;
        let mut a_bt = d_bt;
        let mut a_nh = n_heads as u32;
        let mut a_nkv = n_kv_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut a_pos = start_pos as u32;
        let mut a_cb = cb as u32;
        let mut a_sc = scale;
        unsafe {
            match kv_mode {
                GpuKvMode::Q4_0 | GpuKvMode::TurboQuant => {
                    let mut a_wht = kv_mode.apply_wht_u32();
                    let mut fa_p: [*mut c_void; 14] = [
                        (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_nkv as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_pos as *mut u32) as *mut c_void,
                        (&mut a_cb as *mut u32) as *mut c_void,
                        (&mut a_sc as *mut f32) as *mut c_void,
                        (&mut a_wht as *mut u32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_flash_attn_q4_paged,
                        n_heads as u32, cb as u32, 1, 256, 1, 1, 0, stream, fa_p.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA flash_attn_q4_paged failed"));
                    }
                }
                GpuKvMode::Q8_0 => {
                    let mut fa_p: [*mut c_void; 13] = [
                        (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_ks as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vs as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_nkv as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_pos as *mut u32) as *mut c_void,
                        (&mut a_cb as *mut u32) as *mut c_void,
                        (&mut a_sc as *mut f32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_flash_attn_q8_paged,
                        n_heads as u32, cb as u32, 1, 256, 1, 1, 0, stream, fa_p.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA flash_attn_q8_paged failed"));
                    }
                }
                GpuKvMode::F16 => {
                    let mut fa_p: [*mut c_void; 11] = [
                        (&mut a_q as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_kq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_vq as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_out as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_bt as *mut CUdeviceptr) as *mut c_void,
                        (&mut a_nh as *mut u32) as *mut c_void,
                        (&mut a_nkv as *mut u32) as *mut c_void,
                        (&mut a_hd as *mut u32) as *mut c_void,
                        (&mut a_pos as *mut u32) as *mut c_void,
                        (&mut a_cb as *mut u32) as *mut c_void,
                        (&mut a_sc as *mut f32) as *mut c_void,
                    ];
                    if (self.fns.cu_launch_kernel)(
                        self.fn_flash_attn_f16_paged,
                        n_heads as u32, cb as u32, 1, 256, 1, 1, 0, stream, fa_p.as_mut_ptr(), std::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(ComputeError::InvalidConfig("CUDA flash_attn_f16_paged failed"));
                    }
                }
            }
        }
        Ok(())
    }

    unsafe fn launch_add_inplace(
        &self,
        stream: CUstream,
        d_dst: CUdeviceptr,
        d_src: CUdeviceptr,
        n: usize,
    ) -> Result<()> {
        let mut a_dst = d_dst;
        let mut a_src = d_src;
        let mut a_n = n as u32;
        let mut params: [*mut c_void; 3] = [
            (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
            (&mut a_src as *mut CUdeviceptr) as *mut c_void,
            (&mut a_n as *mut u32) as *mut c_void,
        ];
        let grid_x = (n as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_add_inplace_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel add_inplace_f32 failed",
                ));
            }
        }
        Ok(())
    }

    unsafe fn launch_zero_f32(
        &self,
        stream: CUstream,
        d_buf: CUdeviceptr,
        n: usize,
    ) -> Result<()> {
        if n == 0 || d_buf == 0 {
            return Ok(());
        }
        let mut a_buf = d_buf;
        let mut a_n = n as u32;
        let mut params: [*mut c_void; 2] = [
            (&mut a_buf as *mut CUdeviceptr) as *mut c_void,
            (&mut a_n as *mut u32) as *mut c_void,
        ];
        let grid_x = (n as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_dn_zero_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel cipanion_zero_f32 failed",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_split_q_gate(
        &self,
        stream: CUstream,
        d_qg: CUdeviceptr,
        d_q: CUdeviceptr,
        d_gate: CUdeviceptr,
        batch: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = batch * n_heads * head_dim;
        if total == 0 {
            return Ok(());
        }
        let mut a_qg = d_qg;
        let mut a_q = d_q;
        let mut a_g = d_gate;
        let mut a_b = batch as u32;
        let mut a_nh = n_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut params: [*mut c_void; 6] = [
            (&mut a_qg as *mut CUdeviceptr) as *mut c_void,
            (&mut a_q as *mut CUdeviceptr) as *mut c_void,
            (&mut a_g as *mut CUdeviceptr) as *mut c_void,
            (&mut a_b as *mut u32) as *mut c_void,
            (&mut a_nh as *mut u32) as *mut c_void,
            (&mut a_hd as *mut u32) as *mut c_void,
        ];
        let grid_x = (total as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_dn_split_q_gate_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel cipanion_split_q_gate_f32 failed",
                ));
            }
        }
        Ok(())
    }

    unsafe fn launch_mul_sigmoid_inplace(
        &self,
        stream: CUstream,
        d_out: CUdeviceptr,
        d_gate: CUdeviceptr,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let mut a_o = d_out;
        let mut a_g = d_gate;
        let mut a_tot = total as u32;
        let mut params: [*mut c_void; 3] = [
            (&mut a_o as *mut CUdeviceptr) as *mut c_void,
            (&mut a_g as *mut CUdeviceptr) as *mut c_void,
            (&mut a_tot as *mut u32) as *mut c_void,
        ];
        let grid_x = (total as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_dn_mul_sigmoid_inplace_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel cipanion_mul_sigmoid_inplace_f32 failed",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_split_2d_rows(
        &self,
        stream: CUstream,
        d_src: CUdeviceptr,
        d_a: CUdeviceptr,
        d_b: CUdeviceptr,
        batch: usize,
        src_rows: usize,
        a_rows: usize,
        b_rows: usize,
    ) -> Result<()> {
        let total = batch * (a_rows + b_rows);
        if total == 0 {
            return Ok(());
        }
        let mut a_src = d_src;
        let mut a_da = d_a;
        let mut a_db = d_b;
        let mut a_batch = batch as u32;
        let mut a_sr = src_rows as u32;
        let mut a_ar = a_rows as u32;
        let mut a_br = b_rows as u32;
        let mut params: [*mut c_void; 7] = [
            (&mut a_src as *mut CUdeviceptr) as *mut c_void,
            (&mut a_da as *mut CUdeviceptr) as *mut c_void,
            (&mut a_db as *mut CUdeviceptr) as *mut c_void,
            (&mut a_batch as *mut u32) as *mut c_void,
            (&mut a_sr as *mut u32) as *mut c_void,
            (&mut a_ar as *mut u32) as *mut c_void,
            (&mut a_br as *mut u32) as *mut c_void,
        ];
        let grid_x = (total as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_dn_split_2d_rows_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel cipanion_split_2d_rows_f32 failed",
                ));
            }
        }
        Ok(())
    }

    unsafe fn launch_moe_axpy_inplace(
        &self,
        stream: CUstream,
        d_dst: CUdeviceptr,
        d_src: CUdeviceptr,
        alpha: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a_dst = d_dst;
        let mut a_src = d_src;
        let mut a_alpha = alpha;
        let mut a_n = n as u32;
        let mut params: [*mut c_void; 4] = [
            (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
            (&mut a_src as *mut CUdeviceptr) as *mut c_void,
            (&mut a_alpha as *mut f32) as *mut c_void,
            (&mut a_n as *mut u32) as *mut c_void,
        ];
        let grid_x = (n as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(self.fn_moe_axpy_inplace_f32, grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("CUDA cipanion_axpy_inplace_f32 failed"));
            }
        }
        Ok(())
    }

    unsafe fn launch_moe_gather_rows(
        &self,
        stream: CUstream,
        d_src: CUdeviceptr,
        d_dst: CUdeviceptr,
        d_row_ids: CUdeviceptr,
        k_tok: usize,
        dim: usize,
    ) -> Result<()> {
        let total = k_tok * dim;
        if total == 0 {
            return Ok(());
        }
        let mut a_src = d_src;
        let mut a_dst = d_dst;
        let mut a_ids = d_row_ids;
        let mut a_k = k_tok as u32;
        let mut a_d = dim as u32;
        let mut params: [*mut c_void; 5] = [
            (&mut a_src as *mut CUdeviceptr) as *mut c_void,
            (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
            (&mut a_ids as *mut CUdeviceptr) as *mut c_void,
            (&mut a_k as *mut u32) as *mut c_void,
            (&mut a_d as *mut u32) as *mut c_void,
        ];
        let grid_x = (total as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(self.fn_moe_gather_rows_f32, grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("CUDA cipanion_gather_rows_f32 failed"));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_moe_scatter_axpy_rows(
        &self,
        stream: CUstream,
        d_dst: CUdeviceptr,
        d_src: CUdeviceptr,
        d_row_ids: CUdeviceptr,
        d_weights: CUdeviceptr,
        k_tok: usize,
        dim: usize,
    ) -> Result<()> {
        let total = k_tok * dim;
        if total == 0 {
            return Ok(());
        }
        let mut a_dst = d_dst;
        let mut a_src = d_src;
        let mut a_ids = d_row_ids;
        let mut a_w = d_weights;
        let mut a_k = k_tok as u32;
        let mut a_d = dim as u32;
        let mut params: [*mut c_void; 6] = [
            (&mut a_dst as *mut CUdeviceptr) as *mut c_void,
            (&mut a_src as *mut CUdeviceptr) as *mut c_void,
            (&mut a_ids as *mut CUdeviceptr) as *mut c_void,
            (&mut a_w as *mut CUdeviceptr) as *mut c_void,
            (&mut a_k as *mut u32) as *mut c_void,
            (&mut a_d as *mut u32) as *mut c_void,
        ];
        let grid_x = (total as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(self.fn_moe_scatter_axpy_rows_f32, grid_x, 1, 1, 256, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("CUDA cipanion_scatter_axpy_rows_f32 failed"));
            }
        }
        Ok(())
    }

    unsafe fn launch_softcap_inplace(
        &self,
        stream: CUstream,
        d_x: CUdeviceptr,
        n: usize,
        cap: f32,
    ) -> Result<()> {
        if n == 0 || cap <= 0.0 {
            return Ok(());
        }
        let mut a_x = d_x;
        let mut a_n = n as u32;
        let mut a_cap = cap;
        let mut params: [*mut c_void; 3] = [
            (&mut a_x as *mut CUdeviceptr) as *mut c_void,
            (&mut a_n as *mut u32) as *mut c_void,
            (&mut a_cap as *mut f32) as *mut c_void,
        ];
        let grid_x = (n as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_softcap_inplace_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel softcap_inplace_f32 failed",
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_flash_attn_f16_batch_ext(
        &self,
        stream: CUstream,
        d_q: CUdeviceptr,
        kv_k: CUdeviceptr,
        kv_v: CUdeviceptr,
        d_out: CUdeviceptr,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        batch_size: usize,
        scale: f32,
        softcap: f32,
        sliding_window: usize,
    ) -> Result<()> {
        let mut a_q = d_q;
        let mut a_k = kv_k;
        let mut a_v = kv_v;
        let mut a_out = d_out;
        let mut a_nh = n_heads as u32;
        let mut a_nkv = n_kv_heads as u32;
        let mut a_hd = head_dim as u32;
        let mut a_start = start_pos as u32;
        let mut a_batch = batch_size as u32;
        let mut a_scale = scale;
        let mut a_cap = softcap;
        let mut a_win = sliding_window as u32;
        let mut params: [*mut c_void; 12] = [
            (&mut a_q as *mut CUdeviceptr) as *mut c_void,
            (&mut a_k as *mut CUdeviceptr) as *mut c_void,
            (&mut a_v as *mut CUdeviceptr) as *mut c_void,
            (&mut a_out as *mut CUdeviceptr) as *mut c_void,
            (&mut a_nh as *mut u32) as *mut c_void,
            (&mut a_nkv as *mut u32) as *mut c_void,
            (&mut a_hd as *mut u32) as *mut c_void,
            (&mut a_start as *mut u32) as *mut c_void,
            (&mut a_batch as *mut u32) as *mut c_void,
            (&mut a_scale as *mut f32) as *mut c_void,
            (&mut a_cap as *mut f32) as *mut c_void,
            (&mut a_win as *mut u32) as *mut c_void,
        ];
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_flash_attn_f16_batch_ext,
                n_heads as u32,
                batch_size as u32,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel flash_attn_f16_batch_ext failed",
                ));
            }
        }
        Ok(())
    }

    unsafe fn launch_add_bias(
        &self,
        stream: CUstream,
        d_y: CUdeviceptr,
        d_bias: CUdeviceptr,
        total: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a_y = d_y;
        let mut a_b = d_bias;
        let mut a_tot = total as u32;
        let mut a_dim = dim as u32;
        let mut params: [*mut c_void; 4] = [
            (&mut a_y as *mut CUdeviceptr) as *mut c_void,
            (&mut a_b as *mut CUdeviceptr) as *mut c_void,
            (&mut a_tot as *mut u32) as *mut c_void,
            (&mut a_dim as *mut u32) as *mut c_void,
        ];
        let grid_x = (total as u32).div_ceil(256).max(1);
        unsafe {
            if (self.fns.cu_launch_kernel)(
                self.fn_add_bias_f32,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuLaunchKernel add_bias_f32 failed",
                ));
            }
        }
        Ok(())
    }

    /// Evicts largest cold cached weights from `ws.vram_cache` to reclaim at least `needed_bytes`
    /// of physical VRAM without permanently collapsing future decode cache budget.
    unsafe fn evict_vram_cache_for_bytes(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        needed_bytes: usize,
    ) -> bool {
        if ws.vram_cache.is_empty() {
            return false;
        }
        unsafe {
            if !ws.copy_stream.is_null() {
                let _ = (fns.cu_stream_synchronize)(ws.copy_stream);
            }
            let _ = (fns.cu_stream_synchronize)(ws.stream);
            Self::destroy_all_graphs(fns, &mut ws.resident);
            type VramEvictCandidate = ((usize, u128), bool, u64, u64, usize);
            let mut keys: Vec<VramEvictCandidate> = ws
                .vram_cache
                .iter()
                .filter(|(_, e)| e.owns_allocation)
                .map(|(&k, e)| (k, e.pinned, e.access_count, e.last_tick, e.bytes))
                .collect();
            // Evict unpinned coldest/largest entries first before ever touching pinned tiny norms or hot experts.
            keys.sort_unstable_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
                    .then_with(|| b.4.cmp(&a.4))
            });
            let mut freed = 0usize;
            for (key, _, _, _, _) in keys {
                if let Some(entry) = ws.vram_cache.remove(&key) {
                    if entry.owns_allocation && entry.ptr != 0 {
                        let _ = (fns.cu_mem_free)(entry.ptr);
                    }
                    ws.vram_cache_bytes = ws.vram_cache_bytes.saturating_sub(entry.bytes);
                    freed = freed.saturating_add(entry.bytes);
                    if freed >= needed_bytes {
                        break;
                    }
                }
            }
            let mut free_now = 0usize;
            let mut total_now = 0usize;
            if let Some(get_info) = fns.cu_mem_get_info
                && get_info(&mut free_now, &mut total_now) == CUDA_SUCCESS
                && free_now > 0
            {
                ws.vram_cache_budget = compute_self_healing_vram_budget_with_total(
                    ws.vram_cache_bytes,
                    free_now,
                    total_now,
                    ws.vram_cache_budget,
                    cfg!(target_os = "windows"),
                );
            }
            freed > 0
        }
    }

    unsafe fn enqueue_scratch_htod_dma(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        slot: usize,
        src_ptr: *const c_void,
        w_bytes: usize,
        mark_staging_in_flight: bool,
    ) -> Result<bool> {
        unsafe {
            let (Some(ev_create), Some(ev_rec)) = (fns.cu_event_create, fns.cu_event_record) else {
                return Ok(false);
            };
            if ws.w_scratch_events[slot].is_null() {
                let mut ev = std::ptr::null_mut();
                // CU_EVENT_DISABLE_TIMING = 0x2 for lowest overhead
                if ev_create(&mut ev, 0x2) == CUDA_SUCCESS {
                    ws.w_scratch_events[slot] = ev;
                }
            }
            if ws.w_scratch_events[slot].is_null() {
                return Ok(false);
            }
            let async_dma = !ws.copy_stream.is_null()
                && !ws.resident.capturing_full_graph
                && fns.cu_stream_wait_event.is_some();
            if async_dma {
                let wait_ev = fns.cu_stream_wait_event.unwrap();
                if !ws.w_compute_events[slot].is_null() {
                    let _ = wait_ev(ws.copy_stream, ws.w_compute_events[slot], 0);
                }
                if (fns.cu_memcpy_htod_async)(
                    ws.d_w_scratch[slot],
                    src_ptr,
                    w_bytes,
                    ws.copy_stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemcpyHtoDAsync d_w_scratch (copy_stream) failed",
                    ));
                }
                let _ = ev_rec(ws.w_scratch_events[slot], ws.copy_stream);
                let _ = wait_ev(ws.stream, ws.w_scratch_events[slot], 0);
            } else {
                if !ws.w_compute_events[slot].is_null()
                    && !ws.resident.capturing_full_graph
                    && let Some(wait_ev) = fns.cu_stream_wait_event
                {
                    let _ = wait_ev(ws.stream, ws.w_compute_events[slot], 0);
                }
                if (fns.cu_memcpy_htod_async)(ws.d_w_scratch[slot], src_ptr, w_bytes, ws.stream)
                    != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemcpyHtoDAsync d_w_scratch (pinned) failed",
                    ));
                }
                let _ = ev_rec(ws.w_scratch_events[slot], ws.stream);
            }
            if mark_staging_in_flight {
                ws.w_pinned_in_flight[slot] = true;
            }
            Ok(true)
        }
    }

    unsafe fn upload_scratch_w(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        weight_bytes: &[u8],
    ) -> Result<CUdeviceptr> {
        let w_bytes = weight_bytes.len();
        let slot = ws.w_scratch_idx;
        ws.w_scratch_idx ^= 1;
        unsafe {
            // Record completion fence for the previous slot's compute kernel on `ws.stream`
            // so future reuse of that slot on `copy_stream` overlaps safely without CPU sync.
            if let Some(prev) = ws.w_prev_slot
                && !ws.resident.capturing_full_graph
                && let (Some(ev_create), Some(ev_rec)) = (fns.cu_event_create, fns.cu_event_record)
            {
                if ws.w_compute_events[prev].is_null() {
                    let mut ev = std::ptr::null_mut();
                    if ev_create(&mut ev, 0x2) == CUDA_SUCCESS {
                        ws.w_compute_events[prev] = ev;
                    }
                }
                if !ws.w_compute_events[prev].is_null() {
                    let _ = ev_rec(ws.w_compute_events[prev], ws.stream);
                }
            }

            if ws.w_scratch_cap[slot] < w_bytes {
                if ws.d_w_scratch[slot] != 0 {
                    if !ws.copy_stream.is_null() {
                        let _ = (fns.cu_stream_synchronize)(ws.copy_stream);
                    }
                    let _ = (fns.cu_stream_synchronize)(ws.stream);
                    let _ = (fns.cu_mem_free)(ws.d_w_scratch[slot]);
                    ws.d_w_scratch[slot] = 0;
                    ws.w_scratch_cap[slot] = 0;
                }
                let alloc_len = w_bytes.next_multiple_of(65_536);
                let mut allocated =
                    (fns.cu_mem_alloc)(&mut ws.d_w_scratch[slot], alloc_len) == CUDA_SUCCESS;
                while !allocated && Self::evict_vram_cache_for_bytes(fns, ws, alloc_len) {
                    allocated =
                        (fns.cu_mem_alloc)(&mut ws.d_w_scratch[slot], alloc_len) == CUDA_SUCCESS;
                }
                if !allocated {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemAlloc d_w_scratch failed",
                    ));
                }
                ws.w_scratch_cap[slot] = alloc_len;
            }

            // Use Zero-Copy Pinned Host Bank (cuMemHostRegister) when available, falling back
            // to double-buffered pinned host staging + async copy stream DMA.
            const MAX_PINNED_STAGING: usize = 64 * 1024 * 1024;
            let mut src_ptr = weight_bytes.as_ptr() as *const c_void;
            let mut used_pinned = false;
            let is_bank_pinned = ws
                .pinned_bank
                .as_ref()
                .is_some_and(|bank| bank.contains_range(weight_bytes.as_ptr() as usize, w_bytes));
            if is_bank_pinned {
                used_pinned =
                    Self::enqueue_scratch_htod_dma(fns, ws, slot, src_ptr, w_bytes, false)?;
                if let Some(ref bank) = ws.pinned_bank {
                    bank.record_zero_copy_hit(w_bytes);
                }
            } else if w_bytes <= MAX_PINNED_STAGING
                && let (Some(alloc_h), Some(free_h), Some(ev_sync)) = (
                    fns.cu_mem_alloc_host,
                    fns.cu_mem_free_host,
                    fns.cu_event_synchronize,
                )
            {
                if ws.w_pinned_in_flight[slot] && !ws.w_scratch_events[slot].is_null() {
                    let _ = ev_sync(ws.w_scratch_events[slot]);
                    ws.w_pinned_in_flight[slot] = false;
                }
                if ws.h_w_pinned_cap[slot] < w_bytes {
                    if !ws.h_w_pinned[slot].is_null() {
                        let _ = free_h(ws.h_w_pinned[slot] as *mut c_void);
                        ws.h_w_pinned[slot] = std::ptr::null_mut();
                        ws.h_w_pinned_cap[slot] = 0;
                    }
                    let pin_len = w_bytes.next_multiple_of(65_536).min(MAX_PINNED_STAGING);
                    let mut p = std::ptr::null_mut();
                    if alloc_h(&mut p, pin_len) == CUDA_SUCCESS && !p.is_null() {
                        ws.h_w_pinned[slot] = p as *mut u8;
                        ws.h_w_pinned_cap[slot] = pin_len;
                    }
                }
                if !ws.h_w_pinned[slot].is_null() && ws.h_w_pinned_cap[slot] >= w_bytes {
                    std::ptr::copy_nonoverlapping(
                        weight_bytes.as_ptr(),
                        ws.h_w_pinned[slot],
                        w_bytes,
                    );
                    src_ptr = ws.h_w_pinned[slot] as *const c_void;
                    used_pinned =
                        Self::enqueue_scratch_htod_dma(fns, ws, slot, src_ptr, w_bytes, true)?;
                }
            }

            if !used_pinned {
                if !ws.w_compute_events[slot].is_null()
                    && !ws.resident.capturing_full_graph
                    && let Some(wait_ev) = fns.cu_stream_wait_event
                {
                    let _ = wait_ev(ws.stream, ws.w_compute_events[slot], 0);
                }
                if (fns.cu_memcpy_htod_async)(
                    ws.d_w_scratch[slot],
                    src_ptr,
                    w_bytes,
                    ws.stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig(
                        "CUDA cuMemcpyHtoDAsync d_w_scratch failed",
                    ));
                }
            }
            ws.w_prev_slot = Some(slot);
            ws.vram_cache_misses = ws.vram_cache_misses.saturating_add(1);
            Ok(ws.d_w_scratch[slot])
        }
    }
}

impl Drop for CudaAccelerator {
    fn drop(&mut self) {
        if let Ok(mut ws) = self.workspace.lock() {
            unsafe {
                let _ = (self.fns.cu_ctx_set_current)(self.context);
                if !ws.copy_stream.is_null() {
                    let _ = (self.fns.cu_stream_synchronize)(ws.copy_stream);
                }
                if !ws.stream.is_null() {
                    let _ = (self.fns.cu_stream_synchronize)(ws.stream);
                }
                Self::destroy_all_graphs(&self.fns, &mut ws.resident);
                {
                    let res = &mut ws.resident;
                    for ptr in res
                        .kv_k_layers
                        .drain(..)
                        .chain(res.kv_v_layers.drain(..))
                        .chain(res.kv_k_scales.drain(..))
                        .chain(res.kv_v_scales.drain(..))
                    {
                        if ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(ptr);
                        }
                    }
                }
                {
                    let res = &mut ws.resident;
                    for ptr in [
                        &mut res.d_pos,
                        &mut res.d_hidden,
                        &mut res.d_normed,
                        &mut res.d_q,
                        &mut res.d_k,
                        &mut res.d_v,
                        &mut res.d_attn_out,
                        &mut res.d_proj_out,
                        &mut res.d_gate,
                        &mut res.d_up,
                        &mut res.d_logits,
                        &mut res.d_argmax_part_val,
                        &mut res.d_argmax_part_idx,
                        &mut res.d_argmax_tok,
                        &mut res.d_tc_x_f16,
                        &mut res.d_tc_w_f16,
                        &mut res.d_cublaslt_ws,
                        &mut res.d_x_q8_1,
                        &mut res.d_fa_partial,
                        &mut res.d_block_tables,
                        &mut res.d_q_gate,
                        &mut res.d_attn_gate,
                        &mut res.d_dn_qkv,
                        &mut res.d_dn_z,
                        &mut res.d_dn_beta,
                        &mut res.d_dn_alpha,
                        &mut res.d_dn_conv_out,
                        &mut res.d_dn_tmp,
                        &mut res.d_moe_router,
                        &mut res.d_moe_accum,
                        &mut res.d_moe_in,
                        &mut res.d_moe_tok_ids,
                        &mut res.d_moe_weights,
                        &mut res.d_shexp_dot,
                        &mut res.d_moe_topk_ids,
                        &mut res.d_moe_topk_weights,
                        &mut res.d_moe_bias_tmp,
                    ] {
                        if *ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(*ptr);
                            *ptr = 0;
                        }
                    }
                    for (_, (ptr, _)) in res.deltanet_conv_hist.drain() {
                        if ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(ptr);
                        }
                    }
                    if let Some(free_h) = self.fns.cu_mem_free_host {
                        if !res.h_pinned_pos.is_null() {
                            let _ = free_h(res.h_pinned_pos as *mut c_void);
                            res.h_pinned_pos = std::ptr::null_mut();
                        }
                        if !res.h_pinned_argmax.is_null() {
                            let _ = free_h(res.h_pinned_argmax as *mut c_void);
                            res.h_pinned_argmax = std::ptr::null_mut();
                        }
                        if !res.h_pinned_hidden.is_null() {
                            let _ = free_h(res.h_pinned_hidden as *mut c_void);
                            res.h_pinned_hidden = std::ptr::null_mut();
                            res.h_pinned_hidden_cap = 0;
                        }
                    }
                    for (_, (ptr, _)) in res.deltanet_ssm_state.drain() {
                        if ptr != 0 {
                            let _ = (self.fns.cu_mem_free)(ptr);
                        }
                    }
                    if !res.cublaslt_handle.is_null() {
                        if let Some(lt) = crate::distributed::CublasLtProbe::probe() {
                            lt.destroy_handle(res.cublaslt_handle);
                        }
                        res.cublaslt_handle = std::ptr::null_mut();
                    }
                }
                for (_, entry) in ws.vram_cache.drain() {
                    if entry.owns_allocation && entry.ptr != 0 {
                        let _ = (self.fns.cu_mem_free)(entry.ptr);
                    }
                }
                for (_, slab) in ws.packed_moe_slabs.drain() {
                    if slab.base_ptr != 0 {
                        let _ = (self.fns.cu_mem_free)(slab.base_ptr);
                    }
                }
                ws.packed_moe_bytes = 0;
                ws.vram_miss_heat.clear();
                ws.vram_cache_bytes = 0;
                for slot in 0..2 {
                    if ws.d_w_scratch[slot] != 0 {
                        let _ = (self.fns.cu_mem_free)(ws.d_w_scratch[slot]);
                        ws.d_w_scratch[slot] = 0;
                    }
                    if !ws.h_w_pinned[slot].is_null()
                        && let Some(free_h) = self.fns.cu_mem_free_host
                    {
                        let _ = free_h(ws.h_w_pinned[slot] as *mut c_void);
                        ws.h_w_pinned[slot] = std::ptr::null_mut();
                    }
                    if !ws.w_scratch_events[slot].is_null()
                        && let Some(ev_destroy) = self.fns.cu_event_destroy
                    {
                        let _ = ev_destroy(ws.w_scratch_events[slot]);
                        ws.w_scratch_events[slot] = std::ptr::null_mut();
                    }
                    if !ws.w_compute_events[slot].is_null()
                        && let Some(ev_destroy) = self.fns.cu_event_destroy
                    {
                        let _ = ev_destroy(ws.w_compute_events[slot]);
                        ws.w_compute_events[slot] = std::ptr::null_mut();
                    }
                }
                if ws.d_x != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_x);
                    ws.d_x = 0;
                }
                if ws.d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_y);
                    ws.d_y = 0;
                }
                if ws.d_kv_k != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_kv_k);
                    ws.d_kv_k = 0;
                }
                if ws.d_kv_v != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_kv_v);
                    ws.d_kv_v = 0;
                }
                if self.d_iq_tables != 0 {
                    let _ = (self.fns.cu_mem_free)(self.d_iq_tables);
                }
                if !ws.copy_stream.is_null() {
                    let _ = (self.fns.cu_stream_destroy)(ws.copy_stream);
                    ws.copy_stream = std::ptr::null_mut();
                }
                if !ws.stream.is_null() {
                    let _ = (self.fns.cu_stream_destroy)(ws.stream);
                    ws.stream = std::ptr::null_mut();
                }
                self.pinned_bank.unregister_all_on_ctx_drop();
                if !self.module_quant_fast.is_null()
                    && let Some(unload) = self.fns.cu_module_unload
                {
                    let _ = unload(self.module_quant_fast);
                }
                if !self.module_hpc.is_null()
                    && let Some(unload) = self.fns.cu_module_unload
                {
                    let _ = unload(self.module_hpc);
                }
                if !self.module_deltanet.is_null()
                    && let Some(unload) = self.fns.cu_module_unload
                {
                    let _ = unload(self.module_deltanet);
                }
                if !self.module_lowbit.is_null()
                    && let Some(unload) = self.fns.cu_module_unload
                {
                    let _ = unload(self.module_lowbit);
                }
                if !self.module.is_null()
                    && let Some(unload) = self.fns.cu_module_unload
                {
                    let _ = unload(self.module);
                }
                if let Some(release) = self.fns.cu_primary_ctx_release {
                    let _ = release(self.device);
                }
            }
        }
    }
}

/// Layer-pipeline assignment for one GPU inside [`CudaMultiGpuPool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiGpuLayerPartition {
    pub device_index: usize,
    pub device_name: String,
    pub vram_total_bytes: u64,
    pub start_layer: usize,
    pub end_layer: usize,
}

type CudaTpColShardCache = HashMap<(usize, usize, usize), Arc<Vec<u8>>>;

/// Multi-GPU NVIDIA CUDA Pipeline & Tensor-Parallel Pool spanning all discovered GPUs (`0..N`)
/// with VRAM-proportional layer partitioning and optional NCCL NVLink/PCIe AllReduce.
pub struct CudaMultiGpuPool {
    devices: Vec<CudaAccelerator>,
    ordinals: Vec<i32>,
    tp_size: usize,
    nccl: Option<Arc<crate::distributed::NcclCommunicator>>,
    tp_col_shard_cache: Mutex<CudaTpColShardCache>,
}

impl CudaMultiGpuPool {
    /// Enumerates and initializes every available NVIDIA CUDA device (`0..N`).
    pub fn try_init() -> Option<Self> {
        if let Some(pinned) = std::env::var("CIPANION_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&d| d >= 0)
        {
            let acc = CudaAccelerator::try_init_device_diagnostic(pinned).ok()?;
            return Some(Self {
                devices: vec![acc],
                ordinals: vec![pinned],
                tp_size: 1,
                nccl: None,
                tp_col_shard_cache: Mutex::new(HashMap::new()),
            });
        }
        let mut devices = Vec::new();
        let mut ordinals = Vec::new();
        for ord in 0..16i32 {
            match CudaAccelerator::try_init_device_diagnostic(ord) {
                Ok(acc) => {
                    devices.push(acc);
                    ordinals.push(ord);
                }
                Err(_) => break,
            }
        }
        if devices.is_empty() {
            None
        } else {
            Some(Self {
                devices,
                ordinals,
                tp_size: 1,
                nccl: None,
                tp_col_shard_cache: Mutex::new(HashMap::new()),
            })
        }
    }

    /// Wraps an already-initialized primary GPU and appends any additional CUDA GPUs (`1..N`)
    /// unless `CIPANION_CUDA_DEVICE` explicitly pins this process to one GPU replica.
    pub fn from_primary_and_probe_extras(primary: CudaAccelerator) -> Self {
        if let Some(pinned) = std::env::var("CIPANION_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&d| d >= 0)
        {
            return Self {
                devices: vec![primary],
                ordinals: vec![pinned],
                tp_size: 1,
                nccl: None,
                tp_col_shard_cache: Mutex::new(HashMap::new()),
            };
        }
        let mut devices = vec![primary];
        let mut ordinals = vec![0];
        for ord in 1..16i32 {
            match CudaAccelerator::try_init_device_diagnostic(ord) {
                Ok(acc) => {
                    devices.push(acc);
                    ordinals.push(ord);
                }
                Err(_) => break,
            }
        }
        Self {
            devices,
            ordinals,
            tp_size: 1,
            nccl: None,
            tp_col_shard_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Configures active Tensor Parallel degree (`1..=device_count()`) and initializes an
    /// `NcclCommunicator` clique when `tp_size >= 2 && use_nccl` and `libnccl` is available.
    pub fn configure_tensor_parallel(&mut self, requested_tp: usize, use_nccl: bool) -> usize {
        let max_tp = self.devices.len().max(1);
        let eff = requested_tp.max(1).min(max_tp);
        self.tp_size = eff;
        if eff >= 2 && use_nccl {
            self.nccl = crate::distributed::NcclCommunicator::init_all(&self.ordinals[..eff])
                .ok()
                .map(Arc::new);
        } else {
            self.nccl = None;
        }
        eff
    }

    #[inline]
    pub fn tp_size(&self) -> usize {
        self.tp_size
    }

    #[inline]
    pub fn nccl_comm_active(&self) -> bool {
        self.nccl.is_some()
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    pub fn total_vram_bytes(&self) -> u64 {
        self.devices.iter().map(|d| d.vram_total_bytes()).sum()
    }

    pub fn devices(&self) -> &[CudaAccelerator] {
        &self.devices
    }

    /// Column-Parallel matrix multiply across `tp_size` CUDA GPUs using zero-copy row shards.
    pub fn tp_column_parallel_matmul(
        &self,
        weight: GpuMatrixRef<'_>,
        x_batch: &[f32],
        batch: usize,
        tp_size: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if tp_size == 0 || tp_size > self.devices.len() || weight.n_rows % tp_size != 0 {
            return Err(ComputeError::InvalidConfig(
                "CudaMultiGpuPool::tp_column_parallel_matmul invalid tp_size or row alignment",
            ));
        }
        let local_out = weight.n_rows / tp_size;
        let partials: Vec<Result<Vec<f32>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(tp_size);
            for (rank, dev) in self.devices.iter().enumerate().take(tp_size) {
                handles.push(s.spawn(move || -> Result<Vec<f32>> {
                    let row_shard = crate::distributed::slice_quantized_rows(
                        weight.bytes,
                        weight.ggml_type,
                        weight.n_rows,
                        weight.n_cols,
                        rank * local_out,
                        local_out,
                    )?;
                    let mut out = vec![0.0f32; batch * local_out];
                    dev.matmul(
                        row_shard,
                        weight.ggml_type,
                        local_out,
                        weight.n_cols,
                        x_batch,
                        batch,
                        &mut out,
                    )?;
                    Ok(out)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("CUDA TP column rank thread panicked"))
                .collect()
        });
        partials.into_iter().collect()
    }

    /// Row-Parallel matrix multiply across `tp_size` CUDA GPUs + NCCL/host AllReduce sum.
    pub fn tp_row_parallel_matmul_allreduce(
        &self,
        weight: GpuMatrixRef<'_>,
        rank_inputs: &[Vec<f32>],
        batch: usize,
        tp_size: usize,
    ) -> Result<Vec<f32>> {
        if tp_size == 0
            || tp_size > self.devices.len()
            || weight.n_cols % tp_size != 0
            || rank_inputs.len() != tp_size
        {
            return Err(ComputeError::InvalidConfig(
                "CudaMultiGpuPool::tp_row_parallel_matmul_allreduce invalid tp_size or rank_inputs",
            ));
        }
        let local_in = weight.n_cols / tp_size;
        let weight_addr = weight.bytes.as_ptr() as usize;

        let mut cached_shards: Vec<Arc<Vec<u8>>> = Vec::with_capacity(tp_size);
        {
            let mut cache = self
                .tp_col_shard_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for rank in 0..tp_size {
                let key = (weight_addr, rank, tp_size);
                if let Some(existing) = cache.get(&key) {
                    cached_shards.push(Arc::clone(existing));
                } else {
                    let extracted = Arc::new(crate::distributed::slice_quantized_cols(
                        weight.bytes,
                        weight.ggml_type,
                        weight.n_rows,
                        weight.n_cols,
                        rank * local_in,
                        local_in,
                    )?);
                    if cache.len() < 4096 {
                        cache.insert(key, Arc::clone(&extracted));
                    }
                    cached_shards.push(extracted);
                }
            }
        }

        let partials_res: Result<Vec<Vec<f32>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(tp_size);
            for (rank, (x_local, shard)) in
                rank_inputs.iter().zip(cached_shards.iter()).enumerate()
            {
                let dev = &self.devices[rank];
                let shard_ref = shard.as_slice();
                handles.push(s.spawn(move || -> Result<Vec<f32>> {
                    let mut out = vec![0.0f32; batch * weight.n_rows];
                    dev.matmul(
                        shard_ref,
                        weight.ggml_type,
                        weight.n_rows,
                        local_in,
                        x_local,
                        batch,
                        &mut out,
                    )?;
                    Ok(out)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("CUDA TP row rank thread panicked"))
                .collect::<Result<Vec<Vec<f32>>>>()
        });
        let partials = partials_res?;

        if let Some(ref nccl) = self.nccl
            && nccl.rank_count() == tp_size
            && let Some(reduced) = self.try_nccl_allreduce_partials(nccl, &partials)
        {
            return Ok(reduced);
        }
        crate::distributed::all_reduce_sum_f32(&partials)
    }

    fn try_nccl_allreduce_partials(
        &self,
        nccl: &crate::distributed::NcclCommunicator,
        partials: &[Vec<f32>],
    ) -> Option<Vec<f32>> {
        let count = partials.first()?.len();
        if count == 0 || partials.len() != nccl.rank_count() {
            return None;
        }
        let bytes = count * std::mem::size_of::<f32>();
        let mut d_ptrs = vec![0u64; partials.len()];
        let mut streams: Vec<*mut c_void> = vec![std::ptr::null_mut(); partials.len()];
        let mut guards = Vec::with_capacity(partials.len());
        for (r, p) in partials.iter().enumerate() {
            let dev = &self.devices[r];
            let ws = dev.workspace.lock().ok()?;
            unsafe {
                if (dev.fns.cu_ctx_set_current)(dev.context) != CUDA_SUCCESS {
                    return None;
                }
                let mut ptr: CUdeviceptr = 0;
                if (dev.fns.cu_mem_alloc)(&mut ptr, bytes) != CUDA_SUCCESS {
                    for (pr, old_p) in d_ptrs.iter().enumerate() {
                        if *old_p != 0 {
                            let _ = (self.devices[pr].fns.cu_ctx_set_current)(self.devices[pr].context);
                            let _ = (self.devices[pr].fns.cu_mem_free)(*old_p);
                        }
                    }
                    return None;
                }
                d_ptrs[r] = ptr;
                streams[r] = ws.stream;
                if (dev.fns.cu_memcpy_htod_async)(ptr, p.as_ptr() as *const c_void, bytes, ws.stream)
                    != CUDA_SUCCESS
                {
                    for (pr, old_p) in d_ptrs.iter().enumerate() {
                        if *old_p != 0 {
                            let _ = (self.devices[pr].fns.cu_ctx_set_current)(self.devices[pr].context);
                            let _ = (self.devices[pr].fns.cu_mem_free)(*old_p);
                        }
                    }
                    return None;
                }
            }
            guards.push(ws);
        }
        let reduce_ok =
            unsafe { nccl.all_reduce_sum_f32_device(&d_ptrs, count, &streams) }.is_ok();
        let mut out = vec![0.0f32; count];
        let copy_ok = if reduce_ok {
            let dev0 = &self.devices[0];
            unsafe {
                (dev0.fns.cu_ctx_set_current)(dev0.context) == CUDA_SUCCESS
                    && (dev0.fns.cu_memcpy_dtoh_async)(
                        out.as_mut_ptr() as *mut c_void,
                        d_ptrs[0],
                        bytes,
                        guards[0].stream,
                    ) == CUDA_SUCCESS
                    && (dev0.fns.cu_stream_synchronize)(guards[0].stream) == CUDA_SUCCESS
            }
        } else {
            false
        };
        for (r, &ptr) in d_ptrs.iter().enumerate() {
            if ptr != 0 {
                let dev = &self.devices[r];
                unsafe {
                    let _ = (dev.fns.cu_ctx_set_current)(dev.context);
                    let _ = (dev.fns.cu_mem_free)(ptr);
                }
            }
        }
        drop(guards);
        if copy_ok { Some(out) } else { None }
    }

    /// Computes a VRAM-proportional contiguous layer pipeline split across all GPUs.
    pub fn partition_layers(&self, n_layers: usize) -> Vec<MultiGpuLayerPartition> {
        let vrams: Vec<u64> = self.devices.iter().map(|d| d.vram_total_bytes()).collect();
        let ranges = compute_vram_layer_splits(&vrams, n_layers);
        self.devices
            .iter()
            .enumerate()
            .zip(ranges)
            .map(|((idx, dev), (start_layer, end_layer))| MultiGpuLayerPartition {
                device_index: idx,
                device_name: dev.device_name().to_owned(),
                vram_total_bytes: dev.vram_total_bytes(),
                start_layer,
                end_layer,
            })
            .collect()
    }

    /// Returns the GPU accelerator responsible for `layer_idx` in a `n_layers` model.
    pub fn gpu_for_layer(&self, layer_idx: usize, n_layers: usize) -> &CudaAccelerator {
        let vrams: Vec<u64> = self.devices.iter().map(|d| d.vram_total_bytes()).collect();
        let ranges = compute_vram_layer_splits(&vrams, n_layers);
        for (idx, &(start, end)) in ranges.iter().enumerate() {
            if layer_idx >= start && layer_idx < end {
                return &self.devices[idx];
            }
        }
        &self.devices[0]
    }
}

/// Computes adaptive physical VRAM headroom from live `cuMemGetInfo` telemetry.
/// On Windows WDDM GPUs it scales with observed OS/desktop pressure so batched Tensor Core
/// prefill never spills into slow shared system RAM over PCIe; on dedicated Linux/HPC GPUs
/// it keeps overhead compact to maximize resident weights.
pub fn compute_adaptive_vram_reserve(
    free_bytes: usize,
    total_bytes: usize,
    active_engine_bytes: usize,
    is_wddm: bool,
) -> usize {
    if free_bytes == 0 {
        return 0;
    }
    let mib = 1024 * 1024usize;
    let total = total_bytes.max(free_bytes);
    if is_wddm {
        let os_occupied = total
            .saturating_sub(free_bytes)
            .saturating_sub(active_engine_bytes);
        let target = (384 * mib)
            .max(total / 12)
            .max(os_occupied / 2)
            .min(1280 * mib);
        target.min(free_bytes / 3)
    } else {
        let target = (256 * mib)
            .max(total / 32)
            .clamp(192 * mib, 512 * mib);
        target.min(free_bytes / 4)
    }
}

/// Recomputes dynamic VRAM cache budget using live total VRAM and WDDM/Linux awareness.
pub fn compute_self_healing_vram_budget_with_total(
    cached_bytes: usize,
    free_bytes: usize,
    total_bytes: usize,
    prev_budget: usize,
    is_wddm: bool,
) -> usize {
    if free_bytes == 0 {
        return prev_budget.max(cached_bytes);
    }
    let reserve = compute_adaptive_vram_reserve(free_bytes, total_bytes, cached_bytes, is_wddm);
    let safe_add = free_bytes.saturating_sub(reserve);
    cached_bytes.saturating_add(safe_add).max(cached_bytes)
}

/// Recomputes dynamic VRAM cache budget from live free physical VRAM so transient prefill spikes
/// never permanently collapse decode weight caching.
pub fn compute_self_healing_vram_budget(
    cached_bytes: usize,
    free_bytes: usize,
    prev_budget: usize,
) -> usize {
    compute_self_healing_vram_budget_with_total(
        cached_bytes,
        free_bytes,
        cached_bytes.saturating_add(free_bytes),
        prev_budget,
        cfg!(target_os = "windows"),
    )
}

/// Pure helper computing VRAM-proportional contiguous `[start, end)` layer ranges across GPUs.
pub fn compute_vram_layer_splits(vrams: &[u64], n_layers: usize) -> Vec<(usize, usize)> {
    if vrams.is_empty() {
        return Vec::new();
    }
    let total_vram: u128 = vrams.iter().map(|&v| v.max(1) as u128).sum();
    let mut out = Vec::with_capacity(vrams.len());
    let mut cursor = 0usize;
    for (i, &v) in vrams.iter().enumerate() {
        let end = if i + 1 == vrams.len() {
            n_layers
        } else {
            let share = ((n_layers as u128) * (v.max(1) as u128) + total_vram / 2) / total_vram;
            (cursor + share as usize).min(n_layers)
        };
        out.push((cursor, end));
        cursor = end;
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{quantize_f32_to_q8_0, row_byte_size};

    #[test]
    fn cuda_dynamic_warps_and_packed_moe_vram_slab_lifecycle() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let rows = 128usize;
        let cols = 256usize;
        let stride = row_byte_size(GgmlType::Q8_0, cols).unwrap();
        let mut w_bytes = vec![0u8; rows * stride];
        let mut row_f32 = vec![0.0f32; cols];
        for (c, slot) in row_f32.iter_mut().enumerate() {
            *slot = ((c % 17) as f32 - 8.0) * 0.05;
        }
        let mut row_q = vec![0u8; stride];
        quantize_f32_to_q8_0(&row_f32, &mut row_q).unwrap();
        for r in 0..rows {
            w_bytes[r * stride..(r + 1) * stride].copy_from_slice(&row_q);
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c % 13) as f32 - 6.0) * 0.04).collect();

        let mut outs = Vec::new();
        for &warps in &[2u32, 4u32, 8u32] {
            for &prefer_dp4a in &[true, false] {
                cuda.set_dispatch_config(CudaDispatchConfig {
                    matvec_warps_per_cta: warps,
                    prefer_dp4a,
                    tc_min_batch: 16,
                    tc_strip_mib: 16,
                });
                let mut out = vec![0.0f32; rows];
                cuda.matvec(&w_bytes, GgmlType::Q8_0, rows, cols, &x, &mut out)
                    .unwrap();
                outs.push(out);
            }
        }
        let ref_out = &outs[0];
        for o in &outs[1..] {
            for (&a, &b) in ref_out.iter().zip(o.iter()) {
                assert!((a - b).abs() < 1e-2, "CUDA warp/dp4a parity diff: {a} vs {b}");
            }
        }

        // Packed MoE slab pin / idempotent re-pin / unpin lifecycle
        let pinned = cuda
            .pin_packed_moe_expert(
                0,
                7,
                &[&w_bytes[..stride * 16], &w_bytes[stride * 16..stride * 32], &w_bytes[stride * 32..stride * 48]],
                8 * 1024 * 1024,
            )
            .unwrap();
        assert!(pinned);
        assert_eq!(cuda.packed_moe_vram_stats().0, 1);
        assert!(cuda.packed_moe_vram_stats().1 > 0);
        // Idempotent call
        assert!(
            cuda.pin_packed_moe_expert(
                0,
                7,
                &[&w_bytes[..stride * 16], &w_bytes[stride * 16..stride * 32], &w_bytes[stride * 32..stride * 48]],
                8 * 1024 * 1024,
            )
            .unwrap()
        );
        assert_eq!(cuda.packed_moe_vram_stats().0, 1);
        let freed = cuda.unpin_packed_moe_expert(0, 7);
        assert!(freed > 0);
        assert_eq!(cuda.packed_moe_vram_stats(), (0, 0));
    }

    fn alloc_and_upload_f32(cuda: &CudaAccelerator, data: &[f32]) -> CUdeviceptr {
        let mut d: CUdeviceptr = 0;
        let bytes = std::mem::size_of_val(data).max(4);
        let stream: CUstream = std::ptr::null_mut();
        unsafe {
            assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
            assert_eq!((cuda.fns.cu_mem_alloc)(&mut d, bytes), CUDA_SUCCESS);
            assert_eq!(
                (cuda.fns.cu_memcpy_htod_async)(d, data.as_ptr() as *const c_void, std::mem::size_of_val(data), stream),
                CUDA_SUCCESS
            );
            assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
        }
        d
    }

    fn alloc_dev_bytes(cuda: &CudaAccelerator, bytes: usize) -> CUdeviceptr {
        let mut d: CUdeviceptr = 0;
        unsafe {
            assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
            assert_eq!((cuda.fns.cu_mem_alloc)(&mut d, bytes.max(4)), CUDA_SUCCESS);
        }
        d
    }

    fn download_f32(cuda: &CudaAccelerator, d: CUdeviceptr, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        let stream: CUstream = std::ptr::null_mut();
        unsafe {
            assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
            assert_eq!(
                (cuda.fns.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len * 4, stream),
                CUDA_SUCCESS
            );
            assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
        }
        out
    }

    fn download_bytes(cuda: &CudaAccelerator, d: CUdeviceptr, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let stream: CUstream = std::ptr::null_mut();
        unsafe {
            assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
            assert_eq!(
                (cuda.fns.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, stream),
                CUDA_SUCCESS
            );
            assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
        }
        out
    }

    fn dequantize_q8_1_blocks(raw: &[u8], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        let nb = n / 32;
        for b in 0..nb {
            let off = b * 36;
            let d = crate::float16::f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
            for j in 0..32 {
                let q = raw[off + 4 + j] as i8;
                out[b * 32 + j] = (q as f32) * d;
            }
        }
        out
    }

    #[test]
    fn hpc_fused_rmsnorm_add_swiglu_q8_1_parity() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let dim = 256usize;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) * 0.08).collect();
        let resid: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
        let gate: Vec<f32> = (0..dim).map(|i| ((i % 23) as f32 - 11.0) * 0.12).collect();
        let up: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32 - 8.0) * 0.11).collect();

        let q8_bytes = (dim / 32) * 36;
        let d_x = alloc_and_upload_f32(&cuda, &x);
        let d_resid = alloc_and_upload_f32(&cuda, &resid);
        let d_w = alloc_and_upload_f32(&cuda, &w);
        let d_normed = alloc_dev_bytes(&cuda, dim * 4);
        let d_q8 = alloc_dev_bytes(&cuda, q8_bytes);
        let d_gate = alloc_and_upload_f32(&cuda, &gate);
        let d_up = alloc_and_upload_f32(&cuda, &up);
        let d_swiglu_q8 = alloc_dev_bytes(&cuda, q8_bytes);

        let stream = {
            let ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
            ws.stream
        };

        unsafe {
            assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
            // 1. rmsnorm + Q8_1
            cuda.launch_rmsnorm_q8_1(stream, d_normed, d_x, d_w, d_q8, dim, eps).unwrap();
            assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
        }
        let rms_gpu_f32 = download_f32(&cuda, d_normed, dim);
        let rms_gpu_q8 = dequantize_q8_1_blocks(&download_bytes(&cuda, d_q8, q8_bytes), dim);
        let inv_rms = 1.0f32 / (x.iter().map(|v| v * v).sum::<f32>() / (dim as f32) + eps).sqrt();
        for i in 0..dim {
            let expected = x[i] * inv_rms * w[i];
            assert!((rms_gpu_f32[i] - expected).abs() < 1e-4, "rmsnorm f32 mismatch at {i}");
            assert!((rms_gpu_q8[i] - expected).abs() < 2e-2, "rmsnorm q8_1 mismatch at {i}");
        }

        // 2. add + rmsnorm + Q8_1
        unsafe {
            cuda.launch_add_rmsnorm_q8_1(stream, d_x, d_resid, d_w, d_normed, d_q8, dim, eps).unwrap();
            assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
        }
        let hid_gpu = download_f32(&cuda, d_x, dim);
        let add_norm_q8 = dequantize_q8_1_blocks(&download_bytes(&cuda, d_q8, q8_bytes), dim);
        let added: Vec<f32> = x.iter().zip(resid.iter()).map(|(a, b)| a + b).collect();
        let inv_rms2 = 1.0f32 / (added.iter().map(|v| v * v).sum::<f32>() / (dim as f32) + eps).sqrt();
        for i in 0..dim {
            assert!((hid_gpu[i] - added[i]).abs() < 1e-5, "add residual mismatch at {i}");
            let expected = added[i] * inv_rms2 * w[i];
            assert!((add_norm_q8[i] - expected).abs() < 2e-2, "add_rmsnorm q8_1 mismatch at {i}");
        }

        // 3. swiglu + Q8_1
        unsafe {
            cuda.launch_swiglu_q8_1(stream, d_gate, d_up, d_swiglu_q8, dim).unwrap();
            assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
        }
        let sw_q8 = dequantize_q8_1_blocks(&download_bytes(&cuda, d_swiglu_q8, q8_bytes), dim);
        for i in 0..dim {
            let g = gate[i];
            let expected = (g / (1.0 + (-g).exp())) * up[i];
            assert!((sw_q8[i] - expected).abs() < 2e-2, "swiglu q8_1 mismatch at {i}: got {}, exp {expected}", sw_q8[i]);
        }

        unsafe {
            for ptr in [d_x, d_resid, d_w, d_normed, d_q8, d_gate, d_up, d_swiglu_q8] {
                let _ = (cuda.fns.cu_mem_free)(ptr);
            }
        }
    }

    #[test]
    fn hpc_gpu_argmax_stage1_stage2_parity() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let vocab = 151_936usize;
        let d_pv = alloc_dev_bytes(&cuda, 128 * 4);
        let d_pi = alloc_dev_bytes(&cuda, 128 * 4);
        let d_out = alloc_dev_bytes(&cuda, 4);
        let stream = {
            let ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
            ws.stream
        };

        for &(peak_idx, base_val, peak_val) in &[
            (0usize, -2.0f32, 4.5f32),
            (77_777usize, -10.0f32, -0.25f32),
            (151_935usize, -5.0f32, 9.75f32),
        ] {
            let mut logits: Vec<f32> = (0..vocab)
                .map(|i| base_val - ((i % 31) as f32) * 0.1)
                .collect();
            logits[peak_idx] = peak_val;
            let d_logits = alloc_and_upload_f32(&cuda, &logits);
            let mut got = u32::MAX;
            unsafe {
                assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
                cuda.launch_argmax_f32(stream, d_logits, vocab, d_pv, d_pi, d_out).unwrap();
                assert_eq!(
                    (cuda.fns.cu_memcpy_dtoh_async)((&mut got as *mut u32) as *mut c_void, d_out, 4, stream),
                    CUDA_SUCCESS
                );
                assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
                let _ = (cuda.fns.cu_mem_free)(d_logits);
            }
            assert_eq!(got as usize, peak_idx, "argmax failed for peak_idx={peak_idx}");
        }

        unsafe {
            for ptr in [d_pv, d_pi, d_out] {
                let _ = (cuda.fns.cu_mem_free)(ptr);
            }
        }
    }

    #[test]
    fn hpc_gpu_kv_q4_and_turboquant_flash_attn_parity() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let n_layers = 1usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let max_seq = 128usize;
        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Prepare deterministic prompt sequence (6 tokens) + query token
        let seq_len = 6usize;
        let k_hist: Vec<Vec<f32>> = (0..seq_len)
            .map(|p| (0..kv_dim).map(|c| (((p * 7 + c * 3) % 23) as f32 - 11.0) * 0.08).collect())
            .collect();
        let v_hist: Vec<Vec<f32>> = (0..seq_len)
            .map(|p| (0..kv_dim).map(|c| (((p * 5 + c * 11) % 19) as f32 - 9.0) * 0.09).collect())
            .collect();
        let q_tok: Vec<f32> = (0..q_dim).map(|c| (((c * 13) % 29) as f32 - 14.0) * 0.07).collect();

        // CPU causal FP32 attention reference at final pos (attending over 0..seq_len)
        let mut cpu_ref = vec![0.0f32; q_dim];
        let gqa = n_heads / n_kv_heads;
        for h in 0..n_heads {
            let kvh = h / gqa;
            let q_off = h * head_dim;
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..seq_len {
                let k_off = kvh * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_tok[q_off + d] * k_hist[p][k_off + d];
                }
                scores[p] = dot * scale;
                max_s = max_s.max(scores[p]);
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            for p in 0..seq_len {
                let w = scores[p] / sum_exp;
                let v_off = kvh * head_dim;
                for d in 0..head_dim {
                    cpu_ref[q_off + d] += w * v_hist[p][v_off + d];
                }
            }
        }

        for mode in [GpuKvMode::Q4_0, GpuKvMode::TurboQuant] {
            assert!(cuda.init_gpu_resident_kv_with_mode(n_layers, n_kv_heads, head_dim, max_seq, None, mode));
            assert_eq!(cuda.gpu_resident_kv_mode(), mode);

            let (stream, k_base, ks_base, v_base, vs_base) = {
                let ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
                let res = &ws.resident;
                (
                    ws.stream,
                    res.kv_k_layers[0],
                    res.kv_k_scales[0],
                    res.kv_v_layers[0],
                    res.kv_v_scales[0],
                )
            };
            let mut bt = vec![0u32; max_seq / 16];
            for (bi, slot) in bt.iter_mut().enumerate() {
                *slot = bi as u32;
            }
            let d_bt = alloc_and_upload_f32(&cuda, &bytemuck_u32_as_f32(&bt));
            let d_pos = alloc_dev_bytes(&cuda, 4);

            let batch_n = 4usize;
            let k_batch: Vec<f32> = k_hist[..batch_n].iter().flatten().copied().collect();
            let v_batch: Vec<f32> = v_hist[..batch_n].iter().flatten().copied().collect();
            let d_kb = alloc_and_upload_f32(&cuda, &k_batch);
            let d_vb = alloc_and_upload_f32(&cuda, &v_batch);
            let d_q = alloc_and_upload_f32(&cuda, &q_tok);
            let d_out = alloc_dev_bytes(&cuda, q_dim * 4);
            let d_qb = alloc_and_upload_f32(&cuda, &vec![q_tok.clone(); batch_n].into_iter().flatten().collect::<Vec<_>>());
            let d_out_b = alloc_dev_bytes(&cuda, batch_n * q_dim * 4);
            let d_fa_partial = alloc_dev_bytes(&cuda, n_heads * 4 * (2 + 256) * 4);

            unsafe {
                assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
                // Exercise batch append (pos 0..4) + batch flash attention (finite check)
                cuda.launch_kv_append_batch_mode(
                    stream, mode, k_base, ks_base, v_base, vs_base, d_kb, d_vb, kv_dim, 0, batch_n,
                ).unwrap();
                cuda.launch_flash_attn_batch_mode(
                    stream, mode, d_qb, k_base, ks_base, v_base, vs_base, d_out_b, n_heads, n_kv_heads, head_dim, 0, batch_n,
                ).unwrap();
                // Exercise paged append + paged flash attention on pos 4..5
                let d_kp = alloc_and_upload_f32(&cuda, &k_hist[4]);
                let d_vp = alloc_and_upload_f32(&cuda, &v_hist[4]);
                cuda.launch_kv_append_paged_mode(
                    stream, mode, k_base, ks_base, v_base, vs_base, d_kp, d_vp, d_bt, kv_dim, 4, 1,
                ).unwrap();
                cuda.launch_flash_attn_paged_mode(
                    stream, mode, d_q, k_base, ks_base, v_base, vs_base, d_out, d_bt, n_heads, n_kv_heads, head_dim, 4, 1, scale,
                ).unwrap();
                assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
                let _ = (cuda.fns.cu_mem_free)(d_kp);
                let _ = (cuda.fns.cu_mem_free)(d_vp);

                // Exercise decode dpos append (pos = 5) + split flash attention + reduce_wht
                let pos_u32 = 5u32;
                assert_eq!(
                    (cuda.fns.cu_memcpy_htod_async)(d_pos, (&pos_u32 as *const u32) as *const c_void, 4, stream),
                    CUDA_SUCCESS
                );
                let d_kd = alloc_and_upload_f32(&cuda, &k_hist[5]);
                let d_vd = alloc_and_upload_f32(&cuda, &v_hist[5]);
                cuda.launch_kv_append_dpos(
                    stream, mode, k_base, ks_base, v_base, vs_base, d_kd, d_vd, kv_dim, d_pos,
                ).unwrap();
                cuda.launch_flash_attn_decode_dpos(
                    stream, mode, d_q, k_base, ks_base, v_base, vs_base, d_out,
                    n_heads, n_kv_heads, head_dim, d_pos, d_fa_partial,
                ).unwrap();
                assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
                let _ = (cuda.fns.cu_mem_free)(d_kd);
                let _ = (cuda.fns.cu_mem_free)(d_vd);
            }

            let out_gpu = download_f32(&cuda, d_out, q_dim);
            let max_err = out_gpu
                .iter()
                .zip(cpu_ref.iter())
                .map(|(a, b)| {
                    assert!(a.is_finite(), "non-finite attention output in mode {:?}", mode);
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.10,
                "mode {:?} decode flash attention max_err={max_err} >= 0.10",
                mode
            );

            let out_b = download_f32(&cuda, d_out_b, batch_n * q_dim);
            assert!(out_b.iter().all(|v| v.is_finite()));

            unsafe {
                for ptr in [d_bt, d_pos, d_kb, d_vb, d_q, d_out, d_qb, d_out_b, d_fa_partial] {
                    let _ = (cuda.fns.cu_mem_free)(ptr);
                }
            }
        }
    }

    fn bytemuck_u32_as_f32(v: &[u32]) -> Vec<f32> {
        v.iter().map(|&u| f32::from_bits(u)).collect()
    }

    #[test]
    fn hpc_packed_moe_direct_zero_hash_dispatch() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let hidden_dim = 64usize;
        let ffn_dim = 64usize;
        let stride_h = row_byte_size(GgmlType::Q8_0, hidden_dim).unwrap();
        let stride_f = row_byte_size(GgmlType::Q8_0, ffn_dim).unwrap();

        let make_q8_mat = |rows: usize, cols: usize, stride: usize, bias: f32| -> Vec<u8> {
            let mut bytes = vec![0u8; rows * stride];
            for r in 0..rows {
                let row: Vec<f32> = (0..cols)
                    .map(|c| (((r + c) % 11) as f32 - 5.0) * 0.04 + bias)
                    .collect();
                quantize_f32_to_q8_0(&row, &mut bytes[r * stride..(r + 1) * stride]).unwrap();
            }
            bytes
        };

        let gate_b = make_q8_mat(ffn_dim, hidden_dim, stride_h, 0.01);
        let up_b = make_q8_mat(ffn_dim, hidden_dim, stride_h, -0.02);
        let down_b = make_q8_mat(hidden_dim, ffn_dim, stride_f, 0.015);

        let gate_ref = GpuMatrixRef { bytes: &gate_b, ggml_type: GgmlType::Q8_0, n_rows: ffn_dim, n_cols: hidden_dim };
        let up_ref = GpuMatrixRef { bytes: &up_b, ggml_type: GgmlType::Q8_0, n_rows: ffn_dim, n_cols: hidden_dim };
        let down_ref = GpuMatrixRef { bytes: &down_b, ggml_type: GgmlType::Q8_0, n_rows: hidden_dim, n_cols: ffn_dim };

        assert!(
            cuda.pin_packed_moe_expert_typed(2, 5, Some(gate_ref), up_ref, down_ref, 32 * 1024 * 1024)
                .unwrap()
        );

        let hits_before = cuda.hpc_stats().packed_moe_direct_hits;

        // Test batch = 1
        let x1: Vec<f32> = (0..hidden_dim).map(|c| ((c % 13) as f32 - 6.0) * 0.05).collect();
        let norm_dummy = vec![1.0f32; hidden_dim];
        assert!(cuda.init_gpu_resident_kv_with_mode(1, 2, 64, 32, None, GpuKvMode::Q8_0));

        // Upload x1 directly into d_normed & zero d_moe_accum via workspace helper
        let d_norm_w = alloc_and_upload_f32(&cuda, &norm_dummy);
        {
            let mut ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
            let stream = ws.stream;
            unsafe {
                assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
                let res = &mut ws.resident;
                CudaAccelerator::ensure_device_buf(&cuda.fns, stream, &mut res.d_normed, &mut res.normed_cap, hidden_dim * 4 * 4, 4096).unwrap();
                CudaAccelerator::ensure_device_buf(&cuda.fns, stream, &mut res.d_moe_accum, &mut res.moe_accum_cap, hidden_dim * 4 * 4, 4096).unwrap();
                assert_eq!((cuda.fns.cu_memcpy_htod_async)(ws.resident.d_normed, x1.as_ptr() as *const c_void, hidden_dim * 4, stream), CUDA_SUCCESS);
                let zeros = vec![0.0f32; hidden_dim * 4];
                assert_eq!((cuda.fns.cu_memcpy_htod_async)(ws.resident.d_moe_accum, zeros.as_ptr() as *const c_void, zeros.len() * 4, stream), CUDA_SUCCESS);
                assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
            }
        }
        assert!(cuda.gpu_try_accumulate_packed_moe_expert_resident(2, 5, 1, hidden_dim, None, &[0.75]).unwrap());
        let out_b1 = {
            let ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = (cuda.fns.cu_stream_synchronize)(ws.stream);
            }
            download_f32(&cuda, ws.resident.d_moe_accum, hidden_dim)
        };
        let deq_q8_mat = |bytes: &[u8], rows: usize, cols: usize, stride: usize| -> Vec<f32> {
            let mut m = vec![0.0f32; rows * cols];
            for r in 0..rows {
                crate::quant::dequantize_row(&bytes[r * stride..(r + 1) * stride], GgmlType::Q8_0, &mut m[r * cols..(r + 1) * cols]).unwrap();
            }
            m
        };
        let g_f32 = deq_q8_mat(&gate_b, ffn_dim, hidden_dim, stride_h);
        let u_f32 = deq_q8_mat(&up_b, ffn_dim, hidden_dim, stride_h);
        let d_f32 = deq_q8_mat(&down_b, hidden_dim, ffn_dim, stride_f);
        let mut h_act = vec![0.0f32; ffn_dim];
        for r in 0..ffn_dim {
            let gv: f32 = g_f32[r * hidden_dim..(r + 1) * hidden_dim].iter().zip(x1.iter()).map(|(a, b)| a * b).sum();
            let uv: f32 = u_f32[r * hidden_dim..(r + 1) * hidden_dim].iter().zip(x1.iter()).map(|(a, b)| a * b).sum();
            h_act[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..hidden_dim {
            let ref_y: f32 = d_f32[r * ffn_dim..(r + 1) * ffn_dim].iter().zip(h_act.iter()).map(|(a, b)| a * b).sum::<f32>() * 0.75;
            assert!((out_b1[r] - ref_y).abs() < 0.05, "MoE batch=1 parity err at {r}: {} vs {ref_y}", out_b1[r]);
        }

        // Batch = 4 test
        let mut x4 = Vec::with_capacity(4 * hidden_dim);
        for t in 0..4 {
            x4.extend(x1.iter().map(|v| v * (1.0 + t as f32 * 0.25)));
        }
        {
            let ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
            let stream = ws.stream;
            unsafe {
                assert_eq!((cuda.fns.cu_ctx_set_current)(cuda.context), CUDA_SUCCESS);
                assert_eq!((cuda.fns.cu_memcpy_htod_async)(ws.resident.d_normed, x4.as_ptr() as *const c_void, x4.len() * 4, stream), CUDA_SUCCESS);
                let zeros = vec![0.0f32; 4 * hidden_dim];
                assert_eq!((cuda.fns.cu_memcpy_htod_async)(ws.resident.d_moe_accum, zeros.as_ptr() as *const c_void, zeros.len() * 4, stream), CUDA_SUCCESS);
                assert_eq!((cuda.fns.cu_stream_synchronize)(stream), CUDA_SUCCESS);
            }
        }
        let tok_ids = [0u32, 2u32, 3u32];
        let weights = [0.5f32, 0.8f32, 0.3f32];
        assert!(cuda.gpu_try_accumulate_packed_moe_expert_resident(2, 5, 4, hidden_dim, Some(&tok_ids), &weights).unwrap());

        let accum_ptr = {
            let ws = cuda.workspace.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = (cuda.fns.cu_stream_synchronize)(ws.stream);
            }
            ws.resident.d_moe_accum
        };
        let out_b4 = download_f32(&cuda, accum_ptr, 4 * hidden_dim);
        assert!(out_b4[..hidden_dim].iter().any(|v| v.abs() > 1e-6));
        assert!(out_b4[hidden_dim..2 * hidden_dim].iter().all(|v| v.abs() < 1e-7));
        assert!(out_b4[2 * hidden_dim..4 * hidden_dim].iter().all(|v| v.is_finite()));

        assert!(cuda.hpc_stats().packed_moe_direct_hits >= hits_before + 2);
        let _ = cuda.unpin_packed_moe_expert(2, 5);
        unsafe {
            let _ = (cuda.fns.cu_mem_free)(d_norm_w);
        }
    }

    #[test]
    fn adaptive_vram_reserve_protects_wddm_and_maximizes_hpc_gpu() {
        let mib = 1024 * 1024usize;
        let gib = 1024 * mib;

        // 6 GiB Windows WDDM laptop GPU with ~800 MiB already used by Windows desktop compositor:
        // reserves ~512 MiB so batched RAG prefill does not spill over PCIe shared memory.
        let r_win_6g = compute_adaptive_vram_reserve(5300 * mib, 6 * gib, 0, true);
        assert!(r_win_6g >= 480 * mib && r_win_6g <= 640 * mib, "got {r_win_6g}");

        // 80 GiB headless Linux H100 keeps reserve tightly bounded (<= 512 MiB) so >99% VRAM is usable.
        let r_h100 = compute_adaptive_vram_reserve(78 * gib, 80 * gib, 0, false);
        assert_eq!(r_h100, 512 * mib);

        // Low-VRAM 2 GiB GPU caps safely at <= free / 3 so weights still have room.
        let r_low = compute_adaptive_vram_reserve(900 * mib, 2 * gib, 0, true);
        assert!(r_low <= 300 * mib, "got {r_low}");
    }
}
