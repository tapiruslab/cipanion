//! Zero-dependency dynamic NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) & PTX JIT backend.
//!
//! Dynamically resolves the CUDA Driver API at runtime through the OS loader (`LoadLibraryA` on
//! Windows, `dlopen` on Linux) and JIT-compiles embedded PTX assembly kernels (`sm_50`+) directly
//! inside the NVIDIA display driver—requiring **zero external Cargo crates** and **no CUDA Toolkit
//! (`nvcc`) at build time**.

#![allow(clippy::manual_c_str_literals)]

use std::collections::HashMap;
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
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz, %p_dmz, %p_c_loop, %p_is_lt4;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %chunk, %is, %is_m4, %is_p4, %sc_b0, %sc_b1, %sc_b2, %sc1, %m1, %sc2, %m2, %tmp_u32;
    .reg .u32 %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .u32 %qbyte, %q_lo, %q_hi, %x_idx, %acc_b, %shfl_b;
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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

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

    // Decode d (f16 at blk_ptr + 0)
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

    // Decode dmin (f16 at blk_ptr + 2)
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

    add.u64 %sc_ptr, %blk_ptr, 4;
    mov.u32 %chunk, 0;

L_q4k_chunk_loop:
    setp.lt.u32 %p_c_loop, %chunk, 4;
    @!%p_c_loop bra L_q4k_next_blk;

    // Sub-block 1: is = chunk * 2
    shl.b32 %is, %chunk, 1;
    setp.lt.u32 %p_is_lt4, %is, 4;
    @%p_is_lt4 bra L_q4k_sc1_lt4;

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
    bra L_q4k_sc1_done;

L_q4k_sc1_lt4:
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    ld.global.u8 %sc_b1, [%tmp64 + 4];
    and.b32 %sc1, %sc_b0, 63;
    and.b32 %m1, %sc_b1, 63;

L_q4k_sc1_done:
    // Sub-block 2: is + 1
    add.u32 %is, %is, 1;
    setp.lt.u32 %p_is_lt4, %is, 4;
    @%p_is_lt4 bra L_q4k_sc2_lt4;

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
    bra L_q4k_sc2_done;

L_q4k_sc2_lt4:
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    ld.global.u8 %sc_b1, [%tmp64 + 4];
    and.b32 %sc2, %sc_b0, 63;
    and.b32 %m2, %sc_b1, 63;

L_q4k_sc2_done:
    cvt.rn.f32.u32 %d1, %sc1;
    mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1;
    mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2;
    mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2;
    mul.f32 %min2, %dmin, %min2;

    shl.b32 %tmp_u32, %chunk, 5;
    add.u32 %tmp_u32, %tmp_u32, 16;
    add.u32 %tmp_u32, %tmp_u32, %lane_id;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qs_ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15;
    shr.b32 %q_hi, %qbyte, 4;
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

    // acc += xl * (d1 * q1f - min1) + xh * (d2 * q2f - min2)
    mul.f32 %term, %d1, %q1f;
    sub.f32 %term, %term, %min1;
    fma.rn.f32 %acc, %xl, %term, %acc;

    mul.f32 %term, %d2, %q2f;
    sub.f32 %term, %term, %min2;
    fma.rn.f32 %acc, %xh, %term, %acc;

    add.u32 %chunk, %chunk, 1;
    bra L_q4k_chunk_loop;

L_q4k_next_blk:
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
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz, %p_h_loop;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %half, %is, %ql0, %ql1, %qh_b, %tmp_u32, %q1_u, %q2_u, %q3_u, %q4_u, %x_idx;
    .reg .u32 %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits, %acc_b, %shfl_b;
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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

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

    ld.global.u8 %d_lo, [%blk_ptr + 208];
    ld.global.u8 %d_hi, [%blk_ptr + 209];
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

.visible .entry cipanion_matmul_q4_k_b8(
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
    .reg .u32 %qbyte, %q_lo, %q_hi, %x_idx, %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %sc_ptr, %qs_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %x_stride, %y_stride;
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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %x_stride, %cols;
    shl.b64 %x_stride, %x_stride, 2;
    cvt.u64.u32 %y_stride, %rows;
    shl.b64 %y_stride, %y_stride, 2;

    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 144;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.f32 %acc2, 0f00000000;
    mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000;
    mov.f32 %acc5, 0f00000000;
    mov.f32 %acc6, 0f00000000;
    mov.f32 %acc7, 0f00000000;
    mov.u32 %blk, 0;

L_q4k8_blk_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4k8_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 144;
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

    add.u64 %sc_ptr, %blk_ptr, 4;
    mov.u32 %chunk, 0;

L_q4k8_chunk_loop:
    setp.lt.u32 %p_c_loop, %chunk, 4;
    @!%p_c_loop bra L_q4k8_next_blk;

    shl.b32 %is, %chunk, 1;
    setp.lt.u32 %p_is_lt4, %is, 4;
    @%p_is_lt4 bra L_q4k8_sc1_lt4;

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
    bra L_q4k8_sc1_done;

L_q4k8_sc1_lt4:
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    ld.global.u8 %sc_b1, [%tmp64 + 4];
    and.b32 %sc1, %sc_b0, 63;
    and.b32 %m1, %sc_b1, 63;

L_q4k8_sc1_done:
    add.u32 %is, %is, 1;
    setp.lt.u32 %p_is_lt4, %is, 4;
    @%p_is_lt4 bra L_q4k8_sc2_lt4;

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
    bra L_q4k8_sc2_done;

L_q4k8_sc2_lt4:
    cvt.u64.u32 %tmp64, %is;
    add.u64 %tmp64, %sc_ptr, %tmp64;
    ld.global.u8 %sc_b0, [%tmp64];
    ld.global.u8 %sc_b1, [%tmp64 + 4];
    and.b32 %sc2, %sc_b0, 63;
    and.b32 %m2, %sc_b1, 63;

L_q4k8_sc2_done:
    cvt.rn.f32.u32 %d1, %sc1;
    mul.f32 %d1, %d, %d1;
    cvt.rn.f32.u32 %min1, %m1;
    mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2;
    mul.f32 %d2, %d, %d2;
    cvt.rn.f32.u32 %min2, %m2;
    mul.f32 %min2, %dmin, %min2;

    shl.b32 %tmp_u32, %chunk, 5;
    add.u32 %tmp_u32, %tmp_u32, 16;
    add.u32 %tmp_u32, %tmp_u32, %lane_id;
    cvt.u64.u32 %tmp64, %tmp_u32;
    add.u64 %qs_ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %q_lo, %qbyte, 15;
    shr.b32 %q_hi, %qbyte, 4;
    cvt.rn.f32.u32 %q1f, %q_lo;
    cvt.rn.f32.u32 %q2f, %q_hi;

    mul.f32 %w1, %d1, %q1f;
    sub.f32 %w1, %w1, %min1;
    mul.f32 %w2, %d2, %q2f;
    sub.f32 %w2, %w2, %min2;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp_u32, %chunk, 6;
    add.u32 %x_idx, %x_idx, %tmp_u32;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;

    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc0, %xl, %w1, %acc0;
    fma.rn.f32 %acc0, %xh, %w2, %acc0;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc1, %xl, %w1, %acc1;
    fma.rn.f32 %acc1, %xh, %w2, %acc1;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc2, %xl, %w1, %acc2;
    fma.rn.f32 %acc2, %xh, %w2, %acc2;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc3, %xl, %w1, %acc3;
    fma.rn.f32 %acc3, %xh, %w2, %acc3;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc4, %xl, %w1, %acc4;
    fma.rn.f32 %acc4, %xh, %w2, %acc4;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc5, %xl, %w1, %acc5;
    fma.rn.f32 %acc5, %xh, %w2, %acc5;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc6, %xl, %w1, %acc6;
    fma.rn.f32 %acc6, %xh, %w2, %acc6;

    add.u64 %x_ptr, %x_ptr, %x_stride;
    ld.global.f32 %xl, [%x_ptr];
    ld.global.f32 %xh, [%x_ptr + 128];
    fma.rn.f32 %acc7, %xl, %w1, %acc7;
    fma.rn.f32 %acc7, %xh, %w2, %acc7;

    add.u32 %chunk, %chunk, 1;
    bra L_q4k8_chunk_loop;

L_q4k8_next_blk:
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

.visible .entry cipanion_matmul_q6_k_b8(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz, %p_h_loop;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %half, %is, %ql0, %ql1, %qh_b, %tmp_u32, %q1_u, %q2_u, %q3_u, %q4_u, %x_idx;
    .reg .u32 %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits, %acc_b, %shfl_b;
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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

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

    ld.global.u8 %d_lo, [%blk_ptr + 208];
    ld.global.u8 %d_hi, [%blk_ptr + 209];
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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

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
"#,
    "\0"
);

struct CudaDriverFns {
    cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_module_unload: Option<unsafe extern "C" fn(CUmodule) -> CUresult>,
    cu_primary_ctx_release: Option<unsafe extern "C" fn(CUdevice) -> CUresult>,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_memcpy_htod_async:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cu_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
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
}

#[derive(Default)]
struct DeviceWorkspace {
    stream: CUstream,
    /// Pointer-independent content-addressed VRAM weight cache: `(byte_len, fingerprint_128)`.
    /// Survives ring-buffer slot rotations without duplicating VRAM or triggering PCIe re-uploads.
    vram_cache: HashMap<(usize, u128), CUdeviceptr>,
    vram_cache_bytes: usize,
    vram_cache_budget: usize,
    vram_cache_hits: u64,
    vram_cache_misses: u64,
    d_w_scratch: CUdeviceptr,
    w_scratch_cap: usize,
    d_x: CUdeviceptr,
    x_cap: usize,
    d_y: CUdeviceptr,
    y_cap: usize,
    d_kv_k: CUdeviceptr,
    kv_k_cap: usize,
    d_kv_v: CUdeviceptr,
    kv_v_cap: usize,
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
    fn_matvec_f32: CUfunction,
    fn_matvec_f16: CUfunction,
    fn_matvec_q8_0: CUfunction,
    fn_matvec_q4_0: CUfunction,
    fn_matvec_q5_0: CUfunction,
    fn_matvec_q5_1: CUfunction,
    fn_matvec_q4_k: CUfunction,
    fn_matvec_q5_k: CUfunction,
    fn_matvec_q6_k: CUfunction,
    fn_matmul_q4_k_b8: CUfunction,
    fn_matmul_q6_k_b8: CUfunction,
    fn_flash_attn_f32: CUfunction,
    fn_flash_attn_f16: CUfunction,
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
            let mut fn_matvec_f16: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q8_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_1: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q5_k: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q6_k: CUfunction = std::ptr::null_mut();
            let mut fn_matmul_q4_k_b8: CUfunction = std::ptr::null_mut();
            let mut fn_matmul_q6_k_b8: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f32: CUfunction = std::ptr::null_mut();
            let mut fn_flash_attn_f16: CUfunction = std::ptr::null_mut();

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
                &mut fn_matmul_q6_k_b8,
                module,
                b"cipanion_matmul_q6_k_b8\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction matmul_q6_k_b8 failed: {rc}"));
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

            let mut stream: CUstream = std::ptr::null_mut();
            let rc = cu_stream_create(&mut stream, 1); // CU_STREAM_NON_BLOCKING
            if rc != CUDA_SUCCESS {
                stream = std::ptr::null_mut();
            }

            // Query live free VRAM via `cuMemGetInfo` so we NEVER spill over physical GDDR into
            // slow Windows WDDM shared system RAM (reserve >= 320 MiB headroom on >= 2 GiB GPUs).
            let mut free_mem = 0usize;
            let mut live_total_mem = total_mem;
            let vram_cache_budget = if let Some(get_info) = cu_mem_get_info
                && get_info(&mut free_mem, &mut live_total_mem) == CUDA_SUCCESS
                && free_mem > 0
            {
                let reserve = (320 * 1024 * 1024usize).min(free_mem / 5);
                let safe_free = free_mem.saturating_sub(reserve);
                ((safe_free as f64) * 0.95) as usize
            } else {
                ((total_mem as f64) * 0.72) as usize
            };
            let workspace = DeviceWorkspace {
                stream,
                vram_cache_budget,
                ..DeviceWorkspace::default()
            };

            Ok(Self {
                device_name,
                vram_total_bytes: total_mem as u64,
                device: dev,
                context,
                module,
                fn_matvec_f32,
                fn_matvec_f16,
                fn_matvec_q8_0,
                fn_matvec_q4_0,
                fn_matvec_q5_0,
                fn_matvec_q5_1,
                fn_matvec_q4_k,
                fn_matvec_q5_k,
                fn_matvec_q6_k,
                fn_matmul_q4_k_b8,
                fn_matmul_q6_k_b8,
                fn_flash_attn_f32,
                fn_flash_attn_f16,
                fns: CudaDriverFns {
                    cu_ctx_set_current,
                    cu_module_unload,
                    cu_primary_ctx_release,
                    cu_mem_alloc,
                    cu_mem_free,
                    cu_memcpy_htod_async,
                    cu_memcpy_dtoh_async,
                    cu_stream_synchronize,
                    cu_stream_destroy,
                    cu_launch_kernel,
                },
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
                | GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
        )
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
            total_y_bytes = total_y_bytes.saturating_add(std::mem::size_of_val(t.out_batch));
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
            let x_one_bytes = (n_cols * std::mem::size_of::<f32>()) as u64;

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

            if (self.fns.cu_memcpy_htod_async)(
                ws.d_x,
                x_batch.as_ptr() as *const c_void,
                x_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuMemcpyHtoDAsync d_x failed"));
            }

            let mut y_offset_bytes = 0u64;
            for t in tasks.iter_mut() {
                let func = match t.weight_type {
                    GgmlType::F32 => self.fn_matvec_f32,
                    GgmlType::F16 => self.fn_matvec_f16,
                    GgmlType::Q8_0 => self.fn_matvec_q8_0,
                    GgmlType::Q4_0 => self.fn_matvec_q4_0,
                    GgmlType::Q5_0 => self.fn_matvec_q5_0,
                    GgmlType::Q5_1 => self.fn_matvec_q5_1,
                    GgmlType::Q4_K => self.fn_matvec_q4_k,
                    GgmlType::Q5_K => self.fn_matvec_q5_k,
                    GgmlType::Q6_K => self.fn_matvec_q6_k,
                    other => return Err(ComputeError::UnsupportedQuantType(other)),
                };

                let w_bytes = t.weight_bytes.len();
                let y_task_bytes = std::mem::size_of_val(t.out_batch);
                let y_one_bytes = (t.n_rows * std::mem::size_of::<f32>()) as u64;
                let cache_key = (w_bytes, weight_fingerprint_128(t.weight_bytes));

                let d_w = if let Some(&cached_ptr) = ws.vram_cache.get(&cache_key) {
                    ws.vram_cache_hits = ws.vram_cache_hits.saturating_add(1);
                    cached_ptr
                } else if ws.vram_cache_bytes.saturating_add(w_bytes) <= ws.vram_cache_budget {
                    let mut dev_ptr: CUdeviceptr = 0;
                    if (self.fns.cu_mem_alloc)(&mut dev_ptr, w_bytes) == CUDA_SUCCESS {
                        if (self.fns.cu_memcpy_htod_async)(
                            dev_ptr,
                            t.weight_bytes.as_ptr() as *const c_void,
                            w_bytes,
                            ws.stream,
                        ) != CUDA_SUCCESS
                        {
                            let _ = (self.fns.cu_mem_free)(dev_ptr);
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuMemcpyHtoDAsync d_w failed",
                            ));
                        }
                        ws.vram_cache.insert(cache_key, dev_ptr);
                        ws.vram_cache_bytes = ws.vram_cache_bytes.saturating_add(w_bytes);
                        ws.vram_cache_misses = ws.vram_cache_misses.saturating_add(1);
                        dev_ptr
                    } else {
                        Self::upload_scratch_w(&self.fns, &mut ws, t.weight_bytes)?
                    }
                } else {
                    Self::upload_scratch_w(&self.fns, &mut ws, t.weight_bytes)?
                };

                let grid_x = (t.n_rows as u32).div_ceil(4).max(1);
                let mut arg_w: CUdeviceptr = d_w;
                let mut arg_rows: u32 = t.n_rows as u32;
                let mut arg_cols: u32 = n_cols as u32;

                let fn_b8 = match t.weight_type {
                    GgmlType::Q4_K => Some(self.fn_matmul_q4_k_b8),
                    GgmlType::Q6_K => Some(self.fn_matmul_q6_k_b8),
                    _ => None,
                };

                let mut b = 0usize;
                if let Some(func_b8) = fn_b8 {
                    while b + 8 <= batch_size {
                        let mut arg_x: CUdeviceptr = ws.d_x + (b as u64) * x_one_bytes;
                        let mut arg_y: CUdeviceptr =
                            ws.d_y + y_offset_bytes + (b as u64) * y_one_bytes;
                        let mut params: [*mut c_void; 5] = [
                            (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                            (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                            (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                            (&mut arg_rows as *mut u32) as *mut c_void,
                            (&mut arg_cols as *mut u32) as *mut c_void,
                        ];
                        let launch_rc = (self.fns.cu_launch_kernel)(
                            func_b8,
                            grid_x,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            ws.stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if launch_rc != CUDA_SUCCESS {
                            return Err(ComputeError::InvalidConfig(
                                "CUDA cuLaunchKernel matmul_b8 failed",
                            ));
                        }
                        b += 8;
                    }
                }

                while b < batch_size {
                    let mut arg_x: CUdeviceptr = ws.d_x + (b as u64) * x_one_bytes;
                    let mut arg_y: CUdeviceptr =
                        ws.d_y + y_offset_bytes + (b as u64) * y_one_bytes;
                    let mut params: [*mut c_void; 5] = [
                        (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                        (&mut arg_rows as *mut u32) as *mut c_void,
                        (&mut arg_cols as *mut u32) as *mut c_void,
                    ];
                    let launch_rc = (self.fns.cu_launch_kernel)(
                        func,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ws.stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if launch_rc != CUDA_SUCCESS {
                        return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel failed"));
                    }
                    b += 1;
                }

                if (self.fns.cu_memcpy_dtoh_async)(
                    t.out_batch.as_mut_ptr() as *mut c_void,
                    ws.d_y + y_offset_bytes,
                    y_task_bytes,
                    ws.stream,
                ) != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemcpyDtoHAsync d_y failed"));
                }

                y_offset_bytes += y_task_bytes as u64;
            }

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

    unsafe fn upload_scratch_w(
        fns: &CudaDriverFns,
        ws: &mut DeviceWorkspace,
        weight_bytes: &[u8],
    ) -> Result<CUdeviceptr> {
        let w_bytes = weight_bytes.len();
        unsafe {
            if ws.w_scratch_cap < w_bytes {
                if ws.d_w_scratch != 0 {
                    let _ = (fns.cu_mem_free)(ws.d_w_scratch);
                    ws.d_w_scratch = 0;
                    ws.w_scratch_cap = 0;
                }
                let alloc_len = w_bytes.next_multiple_of(65_536);
                if (fns.cu_mem_alloc)(&mut ws.d_w_scratch, alloc_len) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_w_scratch failed"));
                }
                ws.w_scratch_cap = alloc_len;
            }
            if (fns.cu_memcpy_htod_async)(
                ws.d_w_scratch,
                weight_bytes.as_ptr() as *const c_void,
                w_bytes,
                ws.stream,
            ) != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuMemcpyHtoDAsync d_w_scratch failed",
                ));
            }
        }
        ws.vram_cache_misses = ws.vram_cache_misses.saturating_add(1);
        Ok(ws.d_w_scratch)
    }
}

impl Drop for CudaAccelerator {
    fn drop(&mut self) {
        if let Ok(mut ws) = self.workspace.lock() {
            unsafe {
                let _ = (self.fns.cu_ctx_set_current)(self.context);
                for (_, ptr) in ws.vram_cache.drain() {
                    if ptr != 0 {
                        let _ = (self.fns.cu_mem_free)(ptr);
                    }
                }
                ws.vram_cache_bytes = 0;
                if ws.d_w_scratch != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_w_scratch);
                    ws.d_w_scratch = 0;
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
                if !ws.stream.is_null() {
                    let _ = (self.fns.cu_stream_destroy)(ws.stream);
                    ws.stream = std::ptr::null_mut();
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
