//! CUDA PTX kernels for 1-bit / 2-bit / 3-bit / ternary / MXFP4 / Q4_1 GGML quantizations
//! plus coalesced FP16 dequantization kernels for Tensor Core WMMA prefill.

use crate::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XXS,
};

/// Contiguous byte offsets inside the GPU IQ codebook table buffer allocated by `CudaAccelerator`.
pub(crate) const IQ_TABLES_TOTAL_BYTES: usize = 33_920;

/// Packs the 7 static IQ lookup tables from [`crate::iq_tables`] into a single 33,920-byte buffer
/// whose byte offsets match the hardcoded PTX table layout in [`CIPANION_LOWBIT_CUDA_PTX`].
///
/// Layout:
/// - `0..128`: `KSIGNS_IQ2XXS` (`128` B)
/// - `128..2176`: `IQ2XXS_GRID` (`256 * 8 = 2048` B)
/// - `2176..6272`: `IQ2XS_GRID` (`512 * 8 = 4096` B)
/// - `6272..14464`: `IQ2S_GRID` (`1024 * 8 = 8192` B)
/// - `14464..15488`: `IQ3XXS_GRID` (`256 * 4 = 1024` B)
/// - `15488..17536`: `IQ3S_GRID` (`512 * 4 = 2048` B)
/// - `17536..33920`: `IQ1S_GRID` (`2048 * 8 = 16384` B, signed `i8` stored as raw byte)
pub(crate) fn pack_iq_tables_blob() -> Vec<u8> {
    let mut buf = Vec::with_capacity(IQ_TABLES_TOTAL_BYTES);
    buf.extend_from_slice(&KSIGNS_IQ2XXS);
    for row in &IQ2XXS_GRID {
        buf.extend_from_slice(row);
    }
    for row in &IQ2XS_GRID {
        buf.extend_from_slice(row);
    }
    for row in &IQ2S_GRID {
        buf.extend_from_slice(row);
    }
    for row in &IQ3XXS_GRID {
        buf.extend_from_slice(row);
    }
    for row in &IQ3S_GRID {
        buf.extend_from_slice(row);
    }
    for row in &IQ1S_GRID {
        for &v in row {
            buf.push(v as u8);
        }
    }
    debug_assert_eq!(buf.len(), IQ_TABLES_TOTAL_BYTES);
    buf
}

/// Null-terminated PTX 7.0 module (`sm_70+`) containing 13 warp-parallel MatVec kernels
/// (`Q4_1`, `MXFP4`, `Q2_K`, `Q3_K`, `TQ1_0`, `TQ2_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
/// `IQ3_XXS`, `IQ3_S`, `IQ1_S`, `IQ1_M`) and 11 coalesced FP16 dequantizers for WMMA prefill.
pub(crate) const CIPANION_LOWBIT_CUDA_PTX: &str = concat!(
    r#"
.version 7.0
.target sm_70
.address_size 64

.const .f32 cip_mxfp4_lut[16] = {
    0f00000000, 0f3f000000, 0f3f800000, 0f3fc00000,
    0f40000000, 0f40400000, 0f40800000, 0f40c00000,
    0f80000000, 0fbf000000, 0fbf800000, 0fbfc00000,
    0fc0000000, 0fc0400000, 0fc0800000, 0fc0c00000
};

.const .s8 cip_lb_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// ----------------------------------------------------------------------------
// 1. Q4_1 MatVec (32 elems/blk, 20 bytes/blk, 4 warps/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q4_1(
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
    .reg .b16 %d_h, %m_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %q_ptr, %byte_idx64, %x_ptr, %y_ptr, %tmp64;
    .reg .f32 %acc, %d, %m, %qf, %wv, %xv, %shfl_v;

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
    mul.lo.u64 %row_off, %row_off, 20;
    add.u64 %w_base, %w_base, %row_off;

    and.b32 %byte_idx, %lane_id, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane_id, 4;
    shl.b32 %shift, %shift, 2;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_q4_1_blk:
    setp.ge.u32 %p_loop, %blk, %n_blocks;
    @%p_loop bra L_lb_q4_1_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 20;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %m_h, [%blk_ptr + 2];
    cvt.f32.f16 %m, %m_h;

    add.u64 %q_ptr, %blk_ptr, 4;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %nib, %qbyte, %shift;
    and.b32 %nib, %nib, 15;
    cvt.rn.f32.u32 %qf, %nib;
    fma.rn.f32 %wv, %d, %qf, %m;

    shl.b32 %x_idx, %blk, 5;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %blk, %blk, 1;
    bra L_lb_q4_1_blk;

L_lb_q4_1_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 2. MXFP4 MatVec (32 elems/blk, 17 bytes/blk, 4 warps/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_mxfp4(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_z, %p_ff, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %byte_idx, %shift, %exp_b, %d_bits, %qbyte, %nib, %x_idx, %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %q_ptr, %byte_idx64, %lut_base, %lut_ptr, %x_ptr, %y_ptr, %tmp64;
    .reg .f32 %acc, %d, %val, %wv, %xv, %shfl_v;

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
    mul.lo.u64 %row_off, %row_off, 17;
    add.u64 %w_base, %w_base, %row_off;

    and.b32 %byte_idx, %lane_id, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane_id, 4;
    shl.b32 %shift, %shift, 2;
    mov.u64 %lut_base, cip_mxfp4_lut;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_mxfp4_blk:
    setp.ge.u32 %p_loop, %blk, %n_blocks;
    @%p_loop bra L_lb_mxfp4_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 17;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u8 %exp_b, [%blk_ptr];
    setp.eq.u32 %p_z, %exp_b, 0;
    setp.eq.u32 %p_ff, %exp_b, 255;
    shl.b32 %d_bits, %exp_b, 23;
    selp.b32 %d_bits, 4194304, %d_bits, %p_z;
    selp.b32 %d_bits, 0, %d_bits, %p_ff;
    mov.b32 %d, %d_bits;

    add.u64 %q_ptr, %blk_ptr, 1;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %nib, %qbyte, %shift;
    and.b32 %nib, %nib, 15;
    cvt.u64.u32 %tmp64, %nib;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %lut_ptr, %lut_base, %tmp64;
    ld.const.f32 %val, [%lut_ptr];
    mul.f32 %wv, %d, %val;

    shl.b32 %x_idx, %blk, 5;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %blk, %blk, 1;
    bra L_lb_mxfp4_blk;

L_lb_mxfp4_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 3. Q2_K MatVec (256 elems/blk, 84 bytes/blk, 4 warps/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q2_k(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %n_half, %step, %shift, %is_idx, %sc_b, %sc_lo, %sc_hi, %q_off, %qbyte, %qv, %x_idx, %acc_b, %shfl_b, %lane_half;
    .reg .b16 %d_h, %dm_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %lane64;
    .reg .f32 %acc, %d, %dmin, %dl, %ml, %qf, %wv, %xv, %shfl_v;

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
    mul.lo.u64 %row_off, %row_off, 84;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %lane_half, %lane_id, 4;
    cvt.u64.u32 %lane64, %lane_id;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_q2k_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_q2k_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 84;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 80];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 82];
    cvt.f32.f16 %dmin, %dm_h;

    mov.u32 %ib, 0;
L_lb_q2k_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_q2k_next;

    shr.u32 %n_half, %ib, 2;
    and.b32 %step, %ib, 3;
    shl.b32 %shift, %step, 1;
    shl.b32 %is_idx, %ib, 1;
    add.u32 %is_idx, %is_idx, %lane_half;

    cvt.u64.u32 %tmp64, %is_idx;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %sc_b, [%ptr];
    and.b32 %sc_lo, %sc_b, 15;
    shr.u32 %sc_hi, %sc_b, 4;
    cvt.rn.f32.u32 %dl, %sc_lo; mul.f32 %dl, %d, %dl;
    cvt.rn.f32.u32 %ml, %sc_hi; mul.f32 %ml, %dmin, %ml;

    shl.b32 %q_off, %n_half, 5;
    add.u32 %q_off, %q_off, %lane_id;
    add.u32 %q_off, %q_off, 16;
    cvt.u64.u32 %tmp64, %q_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qbyte, [%ptr];
    shr.u32 %qv, %qbyte, %shift;
    and.b32 %qv, %qv, 3;
    cvt.rn.f32.u32 %qf, %qv;
    mul.f32 %wv, %dl, %qf;
    sub.f32 %wv, %wv, %ml;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %step, %ib, 5;
    add.u32 %x_idx, %x_idx, %step;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_q2k_ib;

L_lb_q2k_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_q2k_blk;

L_lb_q2k_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 4. Q3_K MatVec (256 elems/blk, 110 bytes/blk, 4 warps/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q3_k(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_hm, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %lane_half, %n_half, %shift, %is_idx, %a_off, %a_sh, %t_off, %t_sh, %ab, %tb, %lo4, %hi2, %sc_u, %q_off, %qb, %hm_b, %m_bit, %q2, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .s32 %sc_s, %q3_s;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %lane64;
    .reg .f32 %acc, %d, %dl, %qf, %wv, %xv, %shfl_v;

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
    mul.lo.u64 %row_off, %row_off, 110;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %lane_half, %lane_id, 4;
    cvt.u64.u32 %lane64, %lane_id;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_q3k_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_q3k_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 110;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 108];
    cvt.f32.f16 %d, %d_h;

    add.u64 %ptr, %blk_ptr, %lane64;
    ld.global.u8 %hm_b, [%ptr];

    mov.u32 %ib, 0;
L_lb_q3k_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_q3k_next;

    shl.b32 %is_idx, %ib, 1;
    add.u32 %is_idx, %is_idx, %lane_half;
    and.b32 %a_off, %is_idx, 4;
    and.b32 %tmp, %is_idx, 3;
    add.u32 %a_off, %a_off, %tmp;
    add.u32 %a_off, %a_off, 96;
    cvt.u64.u32 %tmp64, %a_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %ab, [%ptr];
    shr.u32 %a_sh, %is_idx, 3;
    shl.b32 %a_sh, %a_sh, 2;
    shr.u32 %lo4, %ab, %a_sh;
    and.b32 %lo4, %lo4, 15;

    and.b32 %t_off, %is_idx, 3;
    add.u32 %t_off, %t_off, 104;
    cvt.u64.u32 %tmp64, %t_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %tb, [%ptr];
    shr.u32 %t_sh, %is_idx, 2;
    shl.b32 %t_sh, %t_sh, 1;
    shr.u32 %hi2, %tb, %t_sh;
    and.b32 %hi2, %hi2, 3;
    shl.b32 %hi2, %hi2, 4;
    or.b32 %sc_u, %lo4, %hi2;
    mov.b32 %sc_s, %sc_u;
    sub.s32 %sc_s, %sc_s, 32;
    cvt.rn.f32.s32 %dl, %sc_s;
    mul.f32 %dl, %d, %dl;

    shr.u32 %n_half, %ib, 2;
    and.b32 %shift, %ib, 3;
    shl.b32 %shift, %shift, 1;
    shl.b32 %q_off, %n_half, 5;
    add.u32 %q_off, %q_off, %lane_id;
    add.u32 %q_off, %q_off, 32;
    cvt.u64.u32 %tmp64, %q_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qb, [%ptr];
    shr.u32 %q2, %qb, %shift;
    and.b32 %q2, %q2, 3;

    mov.u32 %tmp, 1;
    shl.b32 %m_bit, %tmp, %ib;
    and.b32 %tmp, %hm_b, %m_bit;
    setp.ne.u32 %p_hm, %tmp, 0;
    mov.b32 %q3_s, %q2;
    @!%p_hm sub.s32 %q3_s, %q3_s, 4;
    cvt.rn.f32.s32 %qf, %q3_s;
    mul.f32 %wv, %dl, %qf;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_q3k_ib;

L_lb_q3k_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_q3k_blk;

L_lb_q3k_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 5. TQ1_0 MatVec (256 elems/blk, 54 bytes/blk, 4 warps/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_tq1_0(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_lt160, %p_lt240, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %el, %rem, %p_idx, %b_off, %pow3, %qb, %tmp, %x_idx, %acc_b, %shfl_b;
    .reg .s32 %qs_i;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64;
    .reg .f32 %acc, %blk_sum, %d, %qf, %xv, %shfl_v;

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
    mul.lo.u64 %row_off, %row_off, 54;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_tq1_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_tq1_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 54;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 52];
    cvt.f32.f16 %d, %d_h;

    mov.f32 %blk_sum, 0f00000000;
    mov.u32 %ib, 0;
L_lb_tq1_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_tq1_next;

    shl.b32 %el, %ib, 5;
    add.u32 %el, %el, %lane_id;
    setp.lt.u32 %p_lt160, %el, 160;
    @%p_lt160 bra L_lb_tq1_p160;
    setp.lt.u32 %p_lt240, %el, 240;
    @%p_lt240 bra L_lb_tq1_p240;

    sub.u32 %rem, %el, 240;
    shr.u32 %p_idx, %rem, 2;
    and.b32 %b_off, %rem, 3;
    add.u32 %b_off, %b_off, 48;
    bra L_lb_tq1_pow;
L_lb_tq1_p160:
    shr.u32 %p_idx, %el, 5;
    and.b32 %b_off, %el, 31;
    bra L_lb_tq1_pow;
L_lb_tq1_p240:
    sub.u32 %rem, %el, 160;
    shr.u32 %p_idx, %rem, 4;
    and.b32 %b_off, %rem, 15;
    add.u32 %b_off, %b_off, 32;

L_lb_tq1_pow:
    mov.u32 %pow3, 1;
    setp.eq.u32 %p_lt160, %p_idx, 1; @%p_lt160 mov.u32 %pow3, 3;
    setp.eq.u32 %p_lt160, %p_idx, 2; @%p_lt160 mov.u32 %pow3, 9;
    setp.eq.u32 %p_lt160, %p_idx, 3; @%p_lt160 mov.u32 %pow3, 27;
    setp.eq.u32 %p_lt160, %p_idx, 4; @%p_lt160 mov.u32 %pow3, 81;

    cvt.u64.u32 %tmp64, %b_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qb, [%ptr];
    mul.lo.u32 %tmp, %qb, %pow3;
    and.b32 %tmp, %tmp, 255;
    mul.lo.u32 %tmp, %tmp, 3;
    shr.u32 %tmp, %tmp, 8;
    mov.b32 %qs_i, %tmp;
    sub.s32 %qs_i, %qs_i, 1;
    cvt.rn.f32.s32 %qf, %qs_i;

    shl.b32 %x_idx, %blk, 8;
    add.u32 %x_idx, %x_idx, %el;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %blk_sum, %qf, %xv, %blk_sum;

    add.u32 %ib, %ib, 1;
    bra L_lb_tq1_ib;

L_lb_tq1_next:
    fma.rn.f32 %acc, %d, %blk_sum, %acc;
    add.u32 %blk, %blk, 1;
    bra L_lb_tq1_blk;

L_lb_tq1_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 6. TQ2_0 MatVec (256 elems/blk, 66 bytes/blk, 4 warps/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_tq2_0(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %chunk, %shift, %b_off, %qb, %qv, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .s32 %qs_i;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64;
    .reg .f32 %acc, %blk_sum, %d, %qf, %xv, %shfl_v;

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
    mul.lo.u64 %row_off, %row_off, 66;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_tq2_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_tq2_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 66;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr + 64];
    cvt.f32.f16 %d, %d_h;

    mov.f32 %blk_sum, 0f00000000;
    mov.u32 %ib, 0;
L_lb_tq2_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_tq2_next;

    shr.u32 %chunk, %ib, 2;
    and.b32 %shift, %ib, 3;
    shl.b32 %shift, %shift, 1;
    shl.b32 %b_off, %chunk, 5;
    add.u32 %b_off, %b_off, %lane_id;
    cvt.u64.u32 %tmp64, %b_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qb, [%ptr];
    shr.u32 %qv, %qb, %shift;
    and.b32 %qv, %qv, 3;
    mov.b32 %qs_i, %qv;
    sub.s32 %qs_i, %qs_i, 1;
    cvt.rn.f32.s32 %qf, %qs_i;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %blk_sum, %qf, %xv, %blk_sum;

    add.u32 %ib, %ib, 1;
    bra L_lb_tq2_ib;

L_lb_tq2_next:
    fma.rn.f32 %acc, %d, %blk_sum, %acc;
    add.u32 %blk, %blk, 1;
    bra L_lb_tq2_blk;

L_lb_tq2_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 7. IQ2_XXS MatVec (256 elems/blk, 66 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq2_xxs(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %l_idx, %k_idx, %sh_l, %sh_s, %w0_lo, %w0_hi, %w0, %w1_lo, %w1_hi, %w1, %grid_idx, %ksign_idx, %sign_b, %gval, %sc_u, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .b16 %d_h, %u16_a, %u16_b;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k64;
    .reg .f32 %acc, %d, %db, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 66;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %l_idx, %lane_id, 3;
    and.b32 %k_idx, %lane_id, 7;
    shl.b32 %sh_l, %l_idx, 3;
    mul.lo.u32 %sh_s, %l_idx, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq2xxs_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq2xxs_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 66;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq2xxs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq2xxs_next;

    shl.b32 %tmp, %ib, 3;
    add.u32 %tmp, %tmp, 2;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %u16_a, [%ptr];
    ld.global.u16 %u16_b, [%ptr + 2];
    cvt.u32.u16 %w0_lo, %u16_a;
    cvt.u32.u16 %w0_hi, %u16_b;
    shl.b32 %w0_hi, %w0_hi, 16;
    or.b32 %w0, %w0_lo, %w0_hi;

    ld.global.u16 %u16_a, [%ptr + 4];
    ld.global.u16 %u16_b, [%ptr + 6];
    cvt.u32.u16 %w1_lo, %u16_a;
    cvt.u32.u16 %w1_hi, %u16_b;
    shl.b32 %w1_hi, %w1_hi, 16;
    or.b32 %w1, %w1_lo, %w1_hi;

    shr.u32 %sc_u, %w1, 28;
    cvt.rn.f32.u32 %sc_f, %sc_u;
    add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f;
    mul.f32 %db, %db, 0f3e800000;

    shr.u32 %grid_idx, %w0, %sh_l;
    and.b32 %grid_idx, %grid_idx, 255;
    shr.u32 %ksign_idx, %w1, %sh_s;
    and.b32 %ksign_idx, %ksign_idx, 127;

    cvt.u64.u32 %tmp64, %ksign_idx;
    add.u64 %ptr, %tbl_base, %tmp64;
    ld.global.u8 %sign_b, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 128;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;

    shr.u32 %tmp, %sign_b, %k_idx;
    and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq2xxs_ib;

L_lb_iq2xxs_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq2xxs_blk;

L_lb_iq2xxs_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 8. IQ2_XS MatVec (256 elems/blk, 74 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq2_xs(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %lane_half, %l_off, %k_idx, %ib_cpu, %sc_byte, %sc_nib, %q_u, %grid_idx, %ksign_idx, %sign_b, %gval, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .b16 %d_h, %q_u16;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k64;
    .reg .f32 %acc, %d, %db, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 74;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %lane_half, %lane_id, 4;
    shr.u32 %l_off, %lane_id, 3;
    shl.b32 %l_off, %l_off, 1;
    and.b32 %k_idx, %lane_id, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq2xs_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq2xs_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 74;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq2xs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq2xs_next;

    shl.b32 %ib_cpu, %ib, 1;
    add.u32 %ib_cpu, %ib_cpu, %lane_half;

    cvt.u64.u32 %tmp64, %ib;
    add.u64 %ptr, %blk_ptr, 66;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sc_byte, [%ptr];
    shl.b32 %tmp, %lane_half, 2;
    shr.u32 %sc_nib, %sc_byte, %tmp;
    and.b32 %sc_nib, %sc_nib, 15;
    cvt.rn.f32.u32 %sc_f, %sc_nib;
    add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f;
    mul.f32 %db, %db, 0f3e800000;

    shl.b32 %tmp, %ib, 3;
    add.u32 %tmp, %tmp, %l_off;
    add.u32 %tmp, %tmp, 2;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %q_u16, [%ptr];
    cvt.u32.u16 %q_u, %q_u16;
    and.b32 %grid_idx, %q_u, 511;
    shr.u32 %ksign_idx, %q_u, 9;

    cvt.u64.u32 %tmp64, %ksign_idx;
    add.u64 %ptr, %tbl_base, %tmp64;
    ld.global.u8 %sign_b, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 2176;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;

    shr.u32 %tmp, %sign_b, %k_idx;
    and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq2xs_ib;

L_lb_iq2xs_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq2xs_blk;

L_lb_iq2xs_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 9. IQ2_S MatVec (256 elems/blk, 82 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq2_s(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %lane_half, %lane_q8, %k_idx, %sc_byte, %sc_nib, %idx, %qh_b, %hi, %q_b, %grid_idx, %sign_b, %gval, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k64;
    .reg .f32 %acc, %d, %db, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 82;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %lane_half, %lane_id, 4;
    shr.u32 %lane_q8, %lane_id, 3;
    and.b32 %k_idx, %lane_id, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq2s_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq2s_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 82;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq2s_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq2s_next;

    cvt.u64.u32 %tmp64, %ib;
    add.u64 %ptr, %blk_ptr, 74;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sc_byte, [%ptr];
    shl.b32 %tmp, %lane_half, 2;
    shr.u32 %sc_nib, %sc_byte, %tmp;
    and.b32 %sc_nib, %sc_nib, 15;
    cvt.rn.f32.u32 %sc_f, %sc_nib;
    add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f;
    mul.f32 %db, %db, 0f3e800000;

    shl.b32 %idx, %ib, 2;
    add.u32 %idx, %idx, %lane_q8;

    add.u64 %ptr, %blk_ptr, 66;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %qh_b, [%ptr];
    and.b32 %tmp, %idx, 3;
    shl.b32 %tmp, %tmp, 1;
    shr.u32 %hi, %qh_b, %tmp;
    and.b32 %hi, %hi, 3;
    shl.b32 %hi, %hi, 8;

    cvt.u64.u32 %tmp64, %idx;
    add.u64 %ptr, %blk_ptr, 2;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %q_b, [%ptr];
    or.b32 %grid_idx, %q_b, %hi;

    add.u64 %ptr, %blk_ptr, 34;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sign_b, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 6272;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;

    shr.u32 %tmp, %sign_b, %k_idx;
    and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq2s_ib;

L_lb_iq2s_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq2s_blk;

L_lb_iq2s_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 10. IQ3_XXS MatVec (256 elems/blk, 98 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq3_xxs(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %l_idx, %lane_q4, %k4_idx, %k8_idx, %sh_s, %w_lo, %w_hi, %w_u, %sc_u, %ksign_idx, %sign_b, %q_idx, %grid_idx, %gval, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .b16 %d_h, %u16_a, %u16_b;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k4_64;
    .reg .f32 %acc, %d, %db, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 98;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %l_idx, %lane_id, 3;
    shr.u32 %lane_q4, %lane_id, 2;
    and.b32 %k4_idx, %lane_id, 3;
    and.b32 %k8_idx, %lane_id, 7;
    mul.lo.u32 %sh_s, %l_idx, 7;
    cvt.u64.u32 %k4_64, %k4_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq3xxs_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq3xxs_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 98;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq3xxs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq3xxs_next;

    shl.b32 %tmp, %ib, 2;
    add.u32 %tmp, %tmp, 66;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %u16_a, [%ptr];
    ld.global.u16 %u16_b, [%ptr + 2];
    cvt.u32.u16 %w_lo, %u16_a;
    cvt.u32.u16 %w_hi, %u16_b;
    shl.b32 %w_hi, %w_hi, 16;
    or.b32 %w_u, %w_lo, %w_hi;

    shr.u32 %sc_u, %w_u, 28;
    cvt.rn.f32.u32 %sc_f, %sc_u;
    add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f;
    mul.f32 %db, %db, 0f3f000000;

    shr.u32 %ksign_idx, %w_u, %sh_s;
    and.b32 %ksign_idx, %ksign_idx, 127;
    cvt.u64.u32 %tmp64, %ksign_idx;
    add.u64 %ptr, %tbl_base, %tmp64;
    ld.global.u8 %sign_b, [%ptr];

    shl.b32 %q_idx, %ib, 3;
    add.u32 %q_idx, %q_idx, %lane_q4;
    cvt.u64.u32 %tmp64, %q_idx;
    add.u64 %ptr, %blk_ptr, 2;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %grid_idx, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %tbl_base, 14464;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k4_64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;

    shr.u32 %tmp, %sign_b, %k8_idx;
    and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq3xxs_ib;

L_lb_iq3xxs_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq3xxs_blk;

L_lb_iq3xxs_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 11. IQ3_S MatVec (256 elems/blk, 110 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq3_s(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %l_idx, %lane_q4, %k4_idx, %k8_idx, %sc_byte, %sc_nib, %q_idx, %qh_b, %hi, %q_b, %grid_idx, %sign_b, %gval, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .b16 %d_h;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k4_64;
    .reg .f32 %acc, %d, %db, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 110;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %l_idx, %lane_id, 3;
    shr.u32 %lane_q4, %lane_id, 2;
    and.b32 %k4_idx, %lane_id, 3;
    and.b32 %k8_idx, %lane_id, 7;
    cvt.u64.u32 %k4_64, %k4_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq3s_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq3s_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 110;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq3s_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq3s_next;

    shr.u32 %tmp, %ib, 1;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, 106;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sc_byte, [%ptr];
    and.b32 %tmp, %ib, 1;
    shl.b32 %tmp, %tmp, 2;
    shr.u32 %sc_nib, %sc_byte, %tmp;
    and.b32 %sc_nib, %sc_nib, 15;
    shl.b32 %sc_nib, %sc_nib, 1;
    add.u32 %sc_nib, %sc_nib, 1;
    cvt.rn.f32.u32 %sc_f, %sc_nib;
    mul.f32 %db, %d, %sc_f;

    shl.b32 %q_idx, %ib, 3;
    add.u32 %q_idx, %q_idx, %lane_q4;
    cvt.u64.u32 %tmp64, %q_idx;
    add.u64 %ptr, %blk_ptr, 2;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %q_b, [%ptr];

    cvt.u64.u32 %tmp64, %ib;
    add.u64 %ptr, %blk_ptr, 66;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %qh_b, [%ptr];
    and.b32 %tmp, %q_idx, 7;
    shr.u32 %hi, %qh_b, %tmp;
    and.b32 %hi, %hi, 1;
    shl.b32 %hi, %hi, 8;
    or.b32 %grid_idx, %q_b, %hi;

    shl.b32 %tmp, %ib, 2;
    add.u32 %tmp, %tmp, %l_idx;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, 74;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sign_b, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %tbl_base, 15488;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k4_64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;

    shr.u32 %tmp, %sign_b, %k8_idx;
    and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq3s_ib;

L_lb_iq3s_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq3s_blk;

L_lb_iq3s_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 12. IQ1_S MatVec (256 elems/blk, 50 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq1_s(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %l_idx, %k_idx, %sh3, %w_u, %sc_u, %idx, %q_b, %hi, %grid_idx, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .s32 %gv_s;
    .reg .b16 %d_h, %w_u16;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k64;
    .reg .f32 %acc, %d, %dl, %delta, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 50;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %l_idx, %lane_id, 3;
    and.b32 %k_idx, %lane_id, 7;
    mul.lo.u32 %sh3, %l_idx, 3;
    cvt.u64.u32 %k64, %k_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq1s_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq1s_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 50;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq1s_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq1s_next;

    shl.b32 %tmp, %ib, 1;
    add.u32 %tmp, %tmp, 34;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %w_u16, [%ptr];
    cvt.u32.u16 %w_u, %w_u16;

    shr.u32 %sc_u, %w_u, 12;
    and.b32 %sc_u, %sc_u, 7;
    shl.b32 %sc_u, %sc_u, 1;
    add.u32 %sc_u, %sc_u, 1;
    cvt.rn.f32.u32 %sc_f, %sc_u;
    mul.f32 %dl, %d, %sc_f;

    and.b32 %tmp, %w_u, 32768;
    setp.ne.u32 %p_neg, %tmp, 0;
    selp.f32 %delta, 0fbe000000, 0f3e000000, %p_neg;

    shl.b32 %idx, %ib, 2;
    add.u32 %idx, %idx, %l_idx;
    cvt.u64.u32 %tmp64, %idx;
    add.u64 %ptr, %blk_ptr, 2;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %q_b, [%ptr];

    shr.u32 %hi, %w_u, %sh3;
    and.b32 %hi, %hi, 7;
    shl.b32 %hi, %hi, 8;
    or.b32 %grid_idx, %q_b, %hi;

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 17536;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k64;
    ld.global.s8 %gv_s, [%ptr];
    cvt.rn.f32.s32 %qf, %gv_s;
    add.f32 %qf, %qf, %delta;
    mul.f32 %wv, %dl, %qf;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq1s_ib;

L_lb_iq1s_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq1s_blk;

L_lb_iq1s_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 13. IQ1_M MatVec (256 elems/blk, 56 bytes/blk, 6 params)
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq1_m(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_blk, %p_ib, %p_neg, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %ib;
    .reg .u32 %lane_half, %l_idx, %k_idx, %s0, %s1, %s2, %s3, %db0, %db1, %db2, %db3, %d_bits;
    .reg .u32 %j_cpu, %sw, %sh3, %sc_u, %idx, %qh_b, %nib, %q_b, %hi, %grid_idx, %x_idx, %tmp, %acc_b, %shfl_b;
    .reg .s32 %gv_s;
    .reg .b16 %d_h, %u16_t;
    .reg .u64 %w_base, %x_base, %y_base, %tbl_base, %row64, %n_blocks64, %row_off, %blk_ptr, %ptr, %x_ptr, %y_ptr, %tmp64, %k64;
    .reg .f32 %acc, %d, %dl, %delta, %sc_f, %qf, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];
    ld.param.u64 %tbl_base, [param_tables];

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
    mul.lo.u64 %row_off, %row_off, 56;
    add.u64 %w_base, %w_base, %row_off;

    shr.u32 %lane_half, %lane_id, 4;
    shr.u32 %l_idx, %lane_id, 3;
    and.b32 %k_idx, %lane_id, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;
L_lb_iq1m_blk:
    setp.ge.u32 %p_blk, %blk, %n_blocks;
    @%p_blk bra L_lb_iq1m_red;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 56;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u16 %u16_t, [%blk_ptr + 48]; cvt.u32.u16 %s0, %u16_t;
    ld.global.u16 %u16_t, [%blk_ptr + 50]; cvt.u32.u16 %s1, %u16_t;
    ld.global.u16 %u16_t, [%blk_ptr + 52]; cvt.u32.u16 %s2, %u16_t;
    ld.global.u16 %u16_t, [%blk_ptr + 54]; cvt.u32.u16 %s3, %u16_t;
    and.b32 %db0, %s0, 61440; shr.u32 %db0, %db0, 12;
    and.b32 %db1, %s1, 61440; shr.u32 %db1, %db1, 8;
    and.b32 %db2, %s2, 61440; shr.u32 %db2, %db2, 4;
    and.b32 %db3, %s3, 61440;
    or.b32 %d_bits, %db0, %db1;
    or.b32 %d_bits, %d_bits, %db2;
    or.b32 %d_bits, %d_bits, %db3;
    cvt.u16.u32 %d_h, %d_bits;
    cvt.f32.f16 %d, %d_h;

    mov.u32 %ib, 0;
L_lb_iq1m_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib bra L_lb_iq1m_next;

    shl.b32 %j_cpu, %ib, 1;
    add.u32 %j_cpu, %j_cpu, %lane_half;
    shr.u32 %tmp, %j_cpu, 2;
    shl.b32 %tmp, %tmp, 1;
    add.u32 %tmp, %tmp, 48;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %u16_t, [%ptr];
    cvt.u32.u16 %sw, %u16_t;

    and.b32 %tmp, %j_cpu, 3;
    mul.lo.u32 %sh3, %tmp, 3;
    shr.u32 %sc_u, %sw, %sh3;
    and.b32 %sc_u, %sc_u, 7;
    shl.b32 %sc_u, %sc_u, 1;
    add.u32 %sc_u, %sc_u, 1;
    cvt.rn.f32.u32 %sc_f, %sc_u;
    mul.f32 %dl, %d, %sc_f;

    shl.b32 %idx, %ib, 2;
    add.u32 %idx, %idx, %l_idx;
    shr.u32 %tmp, %idx, 1;
    add.u32 %tmp, %tmp, 32;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qh_b, [%ptr];
    and.b32 %tmp, %idx, 1;
    shl.b32 %tmp, %tmp, 2;
    shr.u32 %nib, %qh_b, %tmp;
    and.b32 %nib, %nib, 15;

    and.b32 %tmp, %nib, 8;
    setp.ne.u32 %p_neg, %tmp, 0;
    selp.f32 %delta, 0fbe000000, 0f3e000000, %p_neg;

    cvt.u64.u32 %tmp64, %idx;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %q_b, [%ptr];
    and.b32 %hi, %nib, 7;
    shl.b32 %hi, %hi, 8;
    or.b32 %grid_idx, %q_b, %hi;

    cvt.u64.u32 %tmp64, %grid_idx;
    shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 17536;
    add.u64 %ptr, %ptr, %tmp64;
    add.u64 %ptr, %ptr, %k64;
    ld.global.s8 %gv_s, [%ptr];
    cvt.rn.f32.s32 %qf, %gv_s;
    add.f32 %qf, %qf, %delta;
    mul.f32 %wv, %dl, %qf;

    shl.b32 %x_idx, %blk, 8;
    shl.b32 %tmp, %ib, 5;
    add.u32 %x_idx, %x_idx, %tmp;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %ib, %ib, 1;
    bra L_lb_iq1m_ib;

L_lb_iq1m_next:
    add.u32 %blk, %blk, 1;
    bra L_lb_iq1m_blk;

L_lb_iq1m_red:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ============================================================================
// Coalesced Dequantize-to-FP16 Kernels for Tensor Core WMMA Prefill
// (4 warps/CTA, 1 warp per quantization block)
// ============================================================================

// D1. Q2_K -> FP16
.visible .entry cipanion_dequant_q2_k_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob, %p_ib;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %lane_half, %n_half, %step, %shift, %is_idx, %sc_b, %sc_lo, %sc_hi, %q_off, %qb, %qv;
    .reg .b16 %d_h, %dm_h, %out_h;
    .reg .u64 %src, %dst, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64;
    .reg .f32 %d, %dmin, %dl, %ml, %qf, %wv;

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
    mul.lo.u64 %blk_ptr, %tmp64, 84;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr + 80];
    cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dm_h, [%blk_ptr + 82];
    cvt.f32.f16 %dmin, %dm_h;
    shr.u32 %lane_half, %lane, 4;

    mov.u32 %ib, 0;
L_lb_dq2k_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shr.u32 %n_half, %ib, 2;
    and.b32 %step, %ib, 3;
    shl.b32 %shift, %step, 1;
    shl.b32 %is_idx, %ib, 1;
    add.u32 %is_idx, %is_idx, %lane_half;
    cvt.u64.u32 %tmp64, %is_idx;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %sc_b, [%ptr];
    and.b32 %sc_lo, %sc_b, 15;
    shr.u32 %sc_hi, %sc_b, 4;
    cvt.rn.f32.u32 %dl, %sc_lo; mul.f32 %dl, %d, %dl;
    cvt.rn.f32.u32 %ml, %sc_hi; mul.f32 %ml, %dmin, %ml;

    shl.b32 %q_off, %n_half, 5;
    add.u32 %q_off, %q_off, %lane;
    add.u32 %q_off, %q_off, 16;
    cvt.u64.u32 %tmp64, %q_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qb, [%ptr];
    shr.u32 %qv, %qb, %shift;
    and.b32 %qv, %qv, 3;
    cvt.rn.f32.u32 %qf, %qv;
    mul.f32 %wv, %dl, %qf;
    sub.f32 %wv, %wv, %ml;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dq2k_ib;
}

// D2. Q3_K -> FP16
.visible .entry cipanion_dequant_q3_k_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob, %p_ib, %p_hm;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %lane_half, %n_half, %shift, %is_idx, %a_off, %a_sh, %t_off, %t_sh, %ab, %tb, %lo4, %hi2, %sc_u, %q_off, %qb, %hm_b, %m_bit, %q2;
    .reg .s32 %sc_s, %q3_s;
    .reg .b16 %d_h, %out_h;
    .reg .u64 %src, %dst, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64;
    .reg .f32 %d, %dl, %qf, %wv;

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
    mul.lo.u64 %blk_ptr, %tmp64, 110;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr + 108];
    cvt.f32.f16 %d, %d_h;
    add.u64 %ptr, %blk_ptr, %lane64;
    ld.global.u8 %hm_b, [%ptr];
    shr.u32 %lane_half, %lane, 4;

    mov.u32 %ib, 0;
L_lb_dq3k_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shl.b32 %is_idx, %ib, 1;
    add.u32 %is_idx, %is_idx, %lane_half;
    and.b32 %a_off, %is_idx, 4;
    and.b32 %tmp, %is_idx, 3;
    add.u32 %a_off, %a_off, %tmp;
    add.u32 %a_off, %a_off, 96;
    cvt.u64.u32 %tmp64, %a_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %ab, [%ptr];
    shr.u32 %a_sh, %is_idx, 3; shl.b32 %a_sh, %a_sh, 2;
    shr.u32 %lo4, %ab, %a_sh; and.b32 %lo4, %lo4, 15;

    and.b32 %t_off, %is_idx, 3;
    add.u32 %t_off, %t_off, 104;
    cvt.u64.u32 %tmp64, %t_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %tb, [%ptr];
    shr.u32 %t_sh, %is_idx, 2; shl.b32 %t_sh, %t_sh, 1;
    shr.u32 %hi2, %tb, %t_sh; and.b32 %hi2, %hi2, 3;
    shl.b32 %hi2, %hi2, 4;
    or.b32 %sc_u, %lo4, %hi2;
    mov.b32 %sc_s, %sc_u; sub.s32 %sc_s, %sc_s, 32;
    cvt.rn.f32.s32 %dl, %sc_s; mul.f32 %dl, %d, %dl;

    shr.u32 %n_half, %ib, 2;
    and.b32 %shift, %ib, 3; shl.b32 %shift, %shift, 1;
    shl.b32 %q_off, %n_half, 5; add.u32 %q_off, %q_off, %lane; add.u32 %q_off, %q_off, 32;
    cvt.u64.u32 %tmp64, %q_off;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qb, [%ptr];
    shr.u32 %q2, %qb, %shift; and.b32 %q2, %q2, 3;

    mov.u32 %tmp, 1; shl.b32 %m_bit, %tmp, %ib;
    and.b32 %tmp, %hm_b, %m_bit; setp.ne.u32 %p_hm, %tmp, 0;
    mov.b32 %q3_s, %q2; @!%p_hm sub.s32 %q3_s, %q3_s, 4;
    cvt.rn.f32.s32 %qf, %q3_s;
    mul.f32 %wv, %dl, %qf;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dq3k_ib;
}

// D3. IQ4_XS -> FP16
.visible .entry cipanion_dequant_iq4_xs_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob, %p_ib;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %byte_idx, %shift, %sh_u32, %sl_idx, %sl_byte, %sl_shift, %ls_lo, %ls_hi, %ls, %qbyte, %nib;
    .reg .u16 %sh_u16;
    .reg .s32 %ls_s, %kval_s;
    .reg .b16 %d_h, %out_h;
    .reg .u64 %src, %dst, %blk_ptr, %dst_ptr, %q_ptr, %ptr, %lut_base, %lut_ptr, %tmp64, %lane64, %byte_idx64;
    .reg .f32 %d, %dl, %ls_f, %qf, %wv;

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
    mul.lo.u64 %blk_ptr, %tmp64, 136;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.u16 %sh_u16, [%blk_ptr + 2];
    cvt.u32.u16 %sh_u32, %sh_u16;

    and.b32 %byte_idx, %lane, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane, 4;
    shl.b32 %shift, %shift, 2;
    mov.u64 %lut_base, cip_lb_kvalues_iq4nl;

    mov.u32 %ib, 0;
L_lb_dqiq4xs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shr.u32 %sl_idx, %ib, 1;
    cvt.u64.u32 %tmp64, %sl_idx;
    add.u64 %ptr, %blk_ptr, 4;
    add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sl_byte, [%ptr];
    and.b32 %sl_shift, %ib, 1; shl.b32 %sl_shift, %sl_shift, 2;
    shr.u32 %ls_lo, %sl_byte, %sl_shift; and.b32 %ls_lo, %ls_lo, 15;

    shl.b32 %sl_shift, %ib, 1;
    shr.u32 %ls_hi, %sh_u32, %sl_shift; and.b32 %ls_hi, %ls_hi, 3; shl.b32 %ls_hi, %ls_hi, 4;
    or.b32 %ls, %ls_lo, %ls_hi;
    mov.b32 %ls_s, %ls; sub.s32 %ls_s, %ls_s, 32;
    cvt.rn.f32.s32 %ls_f, %ls_s;
    mul.f32 %dl, %d, %ls_f;

    shl.b32 %sl_idx, %ib, 4;
    cvt.u64.u32 %tmp64, %sl_idx;
    add.u64 %q_ptr, %blk_ptr, 8;
    add.u64 %q_ptr, %q_ptr, %tmp64;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %nib, %qbyte, %shift; and.b32 %nib, %nib, 15;
    cvt.u64.u32 %tmp64, %nib;
    add.u64 %lut_ptr, %lut_base, %tmp64;
    ld.const.s8 %kval_s, [%lut_ptr];
    cvt.rn.f32.s32 %qf, %kval_s;
    mul.f32 %wv, %dl, %qf;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq4xs_ib;
}

// D4. MXFP4 -> FP16 (32 elems/blk)
.visible .entry cipanion_dequant_mxfp4_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob, %p_z, %p_ff;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %exp_b, %d_bits, %byte_idx, %shift, %qbyte, %nib;
    .reg .b16 %out_h;
    .reg .u64 %src, %dst, %blk_ptr, %dst_ptr, %lut_base, %lut_ptr, %ptr, %tmp64, %lane64, %byte_idx64;
    .reg .f32 %d, %val, %wv;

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
    mul.lo.u64 %blk_ptr, %tmp64, 17;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 6;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.u8 %exp_b, [%blk_ptr];
    setp.eq.u32 %p_z, %exp_b, 0;
    setp.eq.u32 %p_ff, %exp_b, 255;
    shl.b32 %d_bits, %exp_b, 23;
    selp.b32 %d_bits, 4194304, %d_bits, %p_z;
    selp.b32 %d_bits, 0, %d_bits, %p_ff;
    mov.b32 %d, %d_bits;

    and.b32 %byte_idx, %lane, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane, 4; shl.b32 %shift, %shift, 2;
    add.u64 %ptr, %blk_ptr, 1;
    add.u64 %ptr, %ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%ptr];
    shr.u32 %nib, %qbyte, %shift; and.b32 %nib, %nib, 15;

    mov.u64 %lut_base, cip_mxfp4_lut;
    cvt.u64.u32 %tmp64, %nib; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %lut_ptr, %lut_base, %tmp64;
    ld.const.f32 %val, [%lut_ptr];
    mul.f32 %wv, %d, %val;
    cvt.rn.f16.f32 %out_h, %wv;
    st.global.b16 [%dst_ptr], %out_h;
    ret;
}

// D5. IQ2_XXS -> FP16 (4 params)
.visible .entry cipanion_dequant_iq2_xxs_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %l_idx, %k_idx, %sh_l, %sh_s, %w0_lo, %w0_hi, %w0, %w1_lo, %w1_hi, %w1, %grid_idx, %ksign_idx, %sign_b, %gval, %sc_u;
    .reg .b16 %d_h, %u16_a, %u16_b, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k64;
    .reg .f32 %d, %db, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 66;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    shr.u32 %l_idx, %lane, 3;
    and.b32 %k_idx, %lane, 7;
    shl.b32 %sh_l, %l_idx, 3;
    mul.lo.u32 %sh_s, %l_idx, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.u32 %ib, 0;
L_lb_dqiq2xxs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shl.b32 %tmp, %ib, 3; add.u32 %tmp, %tmp, 2;
    cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %u16_a, [%ptr]; ld.global.u16 %u16_b, [%ptr + 2];
    cvt.u32.u16 %w0_lo, %u16_a; cvt.u32.u16 %w0_hi, %u16_b; shl.b32 %w0_hi, %w0_hi, 16; or.b32 %w0, %w0_lo, %w0_hi;
    ld.global.u16 %u16_a, [%ptr + 4]; ld.global.u16 %u16_b, [%ptr + 6];
    cvt.u32.u16 %w1_lo, %u16_a; cvt.u32.u16 %w1_hi, %u16_b; shl.b32 %w1_hi, %w1_hi, 16; or.b32 %w1, %w1_lo, %w1_hi;

    shr.u32 %sc_u, %w1, 28;
    cvt.rn.f32.u32 %sc_f, %sc_u; add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f; mul.f32 %db, %db, 0f3e800000;

    shr.u32 %grid_idx, %w0, %sh_l; and.b32 %grid_idx, %grid_idx, 255;
    shr.u32 %ksign_idx, %w1, %sh_s; and.b32 %ksign_idx, %ksign_idx, 127;
    cvt.u64.u32 %tmp64, %ksign_idx; add.u64 %ptr, %tbl_base, %tmp64; ld.global.u8 %sign_b, [%ptr];
    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 128; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;
    shr.u32 %tmp, %sign_b, %k_idx; and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq2xxs_ib;
}

// D6. IQ2_XS -> FP16 (4 params)
.visible .entry cipanion_dequant_iq2_xs_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %lane_half, %l_off, %k_idx, %sc_byte, %sc_nib, %q_u, %grid_idx, %ksign_idx, %sign_b, %gval;
    .reg .b16 %d_h, %q_u16, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k64;
    .reg .f32 %d, %db, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 74;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    shr.u32 %lane_half, %lane, 4;
    shr.u32 %l_off, %lane, 3; shl.b32 %l_off, %l_off, 1;
    and.b32 %k_idx, %lane, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.u32 %ib, 0;
L_lb_dqiq2xs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    cvt.u64.u32 %tmp64, %ib;
    add.u64 %ptr, %blk_ptr, 66; add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sc_byte, [%ptr];
    shl.b32 %tmp, %lane_half, 2; shr.u32 %sc_nib, %sc_byte, %tmp; and.b32 %sc_nib, %sc_nib, 15;
    cvt.rn.f32.u32 %sc_f, %sc_nib; add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f; mul.f32 %db, %db, 0f3e800000;

    shl.b32 %tmp, %ib, 3; add.u32 %tmp, %tmp, %l_off; add.u32 %tmp, %tmp, 2;
    cvt.u64.u32 %tmp64, %tmp; add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %q_u16, [%ptr];
    cvt.u32.u16 %q_u, %q_u16;
    and.b32 %grid_idx, %q_u, 511;
    shr.u32 %ksign_idx, %q_u, 9;

    cvt.u64.u32 %tmp64, %ksign_idx; add.u64 %ptr, %tbl_base, %tmp64; ld.global.u8 %sign_b, [%ptr];
    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 2176; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;
    shr.u32 %tmp, %sign_b, %k_idx; and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq2xs_ib;
}

// D7. IQ2_S -> FP16 (4 params)
.visible .entry cipanion_dequant_iq2_s_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %lane_half, %lane_q8, %k_idx, %sc_byte, %sc_nib, %idx, %qh_b, %hi, %q_b, %grid_idx, %sign_b, %gval;
    .reg .b16 %d_h, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k64;
    .reg .f32 %d, %db, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 82;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    shr.u32 %lane_half, %lane, 4;
    shr.u32 %lane_q8, %lane, 3;
    and.b32 %k_idx, %lane, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.u32 %ib, 0;
L_lb_dqiq2s_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    cvt.u64.u32 %tmp64, %ib;
    add.u64 %ptr, %blk_ptr, 74; add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %sc_byte, [%ptr];
    shl.b32 %tmp, %lane_half, 2; shr.u32 %sc_nib, %sc_byte, %tmp; and.b32 %sc_nib, %sc_nib, 15;
    cvt.rn.f32.u32 %sc_f, %sc_nib; add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f; mul.f32 %db, %db, 0f3e800000;

    shl.b32 %idx, %ib, 2; add.u32 %idx, %idx, %lane_q8;
    add.u64 %ptr, %blk_ptr, 66; add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %qh_b, [%ptr];
    and.b32 %tmp, %idx, 3; shl.b32 %tmp, %tmp, 1; shr.u32 %hi, %qh_b, %tmp; and.b32 %hi, %hi, 3; shl.b32 %hi, %hi, 8;

    cvt.u64.u32 %tmp64, %idx;
    add.u64 %ptr, %blk_ptr, 2; add.u64 %ptr, %ptr, %tmp64; ld.global.u8 %q_b, [%ptr];
    or.b32 %grid_idx, %q_b, %hi;
    add.u64 %ptr, %blk_ptr, 34; add.u64 %ptr, %ptr, %tmp64; ld.global.u8 %sign_b, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 6272; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;
    shr.u32 %tmp, %sign_b, %k_idx; and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq2s_ib;
}

// D8. IQ3_XXS -> FP16 (4 params)
.visible .entry cipanion_dequant_iq3_xxs_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %l_idx, %lane_q4, %k4_idx, %k8_idx, %sh_s, %w_lo, %w_hi, %w_u, %sc_u, %ksign_idx, %sign_b, %q_idx, %grid_idx, %gval;
    .reg .b16 %d_h, %u16_a, %u16_b, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k4_64;
    .reg .f32 %d, %db, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 98;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    shr.u32 %l_idx, %lane, 3;
    shr.u32 %lane_q4, %lane, 2;
    and.b32 %k4_idx, %lane, 3;
    and.b32 %k8_idx, %lane, 7;
    mul.lo.u32 %sh_s, %l_idx, 7;
    cvt.u64.u32 %k4_64, %k4_idx;

    mov.u32 %ib, 0;
L_lb_dqiq3xxs_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shl.b32 %tmp, %ib, 2; add.u32 %tmp, %tmp, 66;
    cvt.u64.u32 %tmp64, %tmp; add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %u16_a, [%ptr]; ld.global.u16 %u16_b, [%ptr + 2];
    cvt.u32.u16 %w_lo, %u16_a; cvt.u32.u16 %w_hi, %u16_b; shl.b32 %w_hi, %w_hi, 16; or.b32 %w_u, %w_lo, %w_hi;

    shr.u32 %sc_u, %w_u, 28;
    cvt.rn.f32.u32 %sc_f, %sc_u; add.f32 %sc_f, %sc_f, 0f3f000000;
    mul.f32 %db, %d, %sc_f; mul.f32 %db, %db, 0f3f000000;

    shr.u32 %ksign_idx, %w_u, %sh_s; and.b32 %ksign_idx, %ksign_idx, 127;
    cvt.u64.u32 %tmp64, %ksign_idx; add.u64 %ptr, %tbl_base, %tmp64; ld.global.u8 %sign_b, [%ptr];

    shl.b32 %q_idx, %ib, 3; add.u32 %q_idx, %q_idx, %lane_q4;
    cvt.u64.u32 %tmp64, %q_idx; add.u64 %ptr, %blk_ptr, 2; add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %grid_idx, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %tbl_base, 14464; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k4_64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;
    shr.u32 %tmp, %sign_b, %k8_idx; and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq3xxs_ib;
}

// D9. IQ3_S -> FP16 (4 params)
.visible .entry cipanion_dequant_iq3_s_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %l_idx, %lane_q4, %k4_idx, %k8_idx, %sc_byte, %sc_nib, %q_idx, %qh_b, %hi, %q_b, %grid_idx, %sign_b, %gval;
    .reg .b16 %d_h, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k4_64;
    .reg .f32 %d, %db, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 110;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    shr.u32 %l_idx, %lane, 3;
    shr.u32 %lane_q4, %lane, 2;
    and.b32 %k4_idx, %lane, 3;
    and.b32 %k8_idx, %lane, 7;
    cvt.u64.u32 %k4_64, %k4_idx;

    mov.u32 %ib, 0;
L_lb_dqiq3s_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shr.u32 %tmp, %ib, 1; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %blk_ptr, 106; add.u64 %ptr, %ptr, %tmp64; ld.global.u8 %sc_byte, [%ptr];
    and.b32 %tmp, %ib, 1; shl.b32 %tmp, %tmp, 2;
    shr.u32 %sc_nib, %sc_byte, %tmp; and.b32 %sc_nib, %sc_nib, 15;
    shl.b32 %sc_nib, %sc_nib, 1; add.u32 %sc_nib, %sc_nib, 1;
    cvt.rn.f32.u32 %sc_f, %sc_nib; mul.f32 %db, %d, %sc_f;

    shl.b32 %q_idx, %ib, 3; add.u32 %q_idx, %q_idx, %lane_q4;
    cvt.u64.u32 %tmp64, %q_idx; add.u64 %ptr, %blk_ptr, 2; add.u64 %ptr, %ptr, %tmp64; ld.global.u8 %q_b, [%ptr];
    cvt.u64.u32 %tmp64, %ib; add.u64 %ptr, %blk_ptr, 66; add.u64 %ptr, %ptr, %tmp64; ld.global.u8 %qh_b, [%ptr];
    and.b32 %tmp, %q_idx, 7; shr.u32 %hi, %qh_b, %tmp; and.b32 %hi, %hi, 1; shl.b32 %hi, %hi, 8;
    or.b32 %grid_idx, %q_b, %hi;

    shl.b32 %tmp, %ib, 2; add.u32 %tmp, %tmp, %l_idx;
    cvt.u64.u32 %tmp64, %tmp; add.u64 %ptr, %blk_ptr, 74; add.u64 %ptr, %ptr, %tmp64; ld.global.u8 %sign_b, [%ptr];

    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %tbl_base, 15488; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k4_64;
    ld.global.u8 %gval, [%ptr];
    cvt.rn.f32.u32 %qf, %gval;
    mul.f32 %wv, %db, %qf;
    shr.u32 %tmp, %sign_b, %k8_idx; and.b32 %tmp, %tmp, 1;
    setp.ne.u32 %p_neg, %tmp, 0;
    @%p_neg neg.f32 %wv, %wv;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq3s_ib;
}

// D10. IQ1_S -> FP16 (4 params)
.visible .entry cipanion_dequant_iq1_s_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %l_idx, %k_idx, %sh3, %w_u, %sc_u, %idx, %q_b, %hi, %grid_idx;
    .reg .s32 %gv_s;
    .reg .b16 %d_h, %w_u16, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k64;
    .reg .f32 %d, %dl, %delta, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 50;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    shr.u32 %l_idx, %lane, 3;
    and.b32 %k_idx, %lane, 7;
    mul.lo.u32 %sh3, %l_idx, 3;
    cvt.u64.u32 %k64, %k_idx;

    mov.u32 %ib, 0;
L_lb_dqiq1s_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shl.b32 %tmp, %ib, 1; add.u32 %tmp, %tmp, 34;
    cvt.u64.u32 %tmp64, %tmp; add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %w_u16, [%ptr]; cvt.u32.u16 %w_u, %w_u16;

    shr.u32 %sc_u, %w_u, 12; and.b32 %sc_u, %sc_u, 7; shl.b32 %sc_u, %sc_u, 1; add.u32 %sc_u, %sc_u, 1;
    cvt.rn.f32.u32 %sc_f, %sc_u; mul.f32 %dl, %d, %sc_f;
    and.b32 %tmp, %w_u, 32768; setp.ne.u32 %p_neg, %tmp, 0;
    selp.f32 %delta, 0fbe000000, 0f3e000000, %p_neg;

    shl.b32 %idx, %ib, 2; add.u32 %idx, %idx, %l_idx;
    cvt.u64.u32 %tmp64, %idx; add.u64 %ptr, %blk_ptr, 2; add.u64 %ptr, %ptr, %tmp64;
    ld.global.u8 %q_b, [%ptr];
    shr.u32 %hi, %w_u, %sh3; and.b32 %hi, %hi, 7; shl.b32 %hi, %hi, 8;
    or.b32 %grid_idx, %q_b, %hi;

    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 17536; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k64;
    ld.global.s8 %gv_s, [%ptr];
    cvt.rn.f32.s32 %qf, %gv_s; add.f32 %qf, %qf, %delta;
    mul.f32 %wv, %dl, %qf;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq1s_ib;
}

// D11. IQ1_M -> FP16 (4 params)
.visible .entry cipanion_dequant_iq1_m_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks,
    .param .u64 param_tables
)
{
    .reg .pred %p_oob, %p_ib, %p_neg;
    .reg .u32 %tmp, %blk, %lane, %total_blocks, %ib, %lane_half, %l_idx, %k_idx, %s0, %s1, %s2, %s3, %db0, %db1, %db2, %db3, %d_bits;
    .reg .u32 %j_cpu, %sw, %sh3, %sc_u, %idx, %qh_b, %nib, %q_b, %hi, %grid_idx;
    .reg .s32 %gv_s;
    .reg .b16 %d_h, %u16_t, %out_h;
    .reg .u64 %src, %dst, %tbl_base, %blk_ptr, %dst_ptr, %ptr, %tmp64, %lane64, %k64;
    .reg .f32 %d, %dl, %delta, %sc_f, %qf, %wv;

    ld.param.u64 %src, [param_src];
    ld.param.u64 %dst, [param_dst];
    ld.param.u32 %total_blocks, [param_total_blocks];
    ld.param.u64 %tbl_base, [param_tables];

    mov.u32 %tmp, %tid.x;
    shr.u32 %blk, %tmp, 5;
    and.b32 %lane, %tmp, 31;
    mov.u32 %tmp, %ctaid.x;
    mad.lo.u32 %blk, %tmp, 4, %blk;
    setp.ge.u32 %p_oob, %blk, %total_blocks;
    @%p_oob ret;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 56;
    add.u64 %blk_ptr, %src, %blk_ptr;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 9;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;

    ld.global.u16 %u16_t, [%blk_ptr + 48]; cvt.u32.u16 %s0, %u16_t;
    ld.global.u16 %u16_t, [%blk_ptr + 50]; cvt.u32.u16 %s1, %u16_t;
    ld.global.u16 %u16_t, [%blk_ptr + 52]; cvt.u32.u16 %s2, %u16_t;
    ld.global.u16 %u16_t, [%blk_ptr + 54]; cvt.u32.u16 %s3, %u16_t;
    and.b32 %db0, %s0, 61440; shr.u32 %db0, %db0, 12;
    and.b32 %db1, %s1, 61440; shr.u32 %db1, %db1, 8;
    and.b32 %db2, %s2, 61440; shr.u32 %db2, %db2, 4;
    and.b32 %db3, %s3, 61440;
    or.b32 %d_bits, %db0, %db1; or.b32 %d_bits, %d_bits, %db2; or.b32 %d_bits, %d_bits, %db3;
    cvt.u16.u32 %d_h, %d_bits;
    cvt.f32.f16 %d, %d_h;

    shr.u32 %lane_half, %lane, 4;
    shr.u32 %l_idx, %lane, 3;
    and.b32 %k_idx, %lane, 7;
    cvt.u64.u32 %k64, %k_idx;

    mov.u32 %ib, 0;
L_lb_dqiq1m_ib:
    setp.ge.u32 %p_ib, %ib, 8;
    @%p_ib ret;

    shl.b32 %j_cpu, %ib, 1; add.u32 %j_cpu, %j_cpu, %lane_half;
    shr.u32 %tmp, %j_cpu, 2; shl.b32 %tmp, %tmp, 1; add.u32 %tmp, %tmp, 48;
    cvt.u64.u32 %tmp64, %tmp; add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u16 %u16_t, [%ptr]; cvt.u32.u16 %sw, %u16_t;

    and.b32 %tmp, %j_cpu, 3; mul.lo.u32 %sh3, %tmp, 3;
    shr.u32 %sc_u, %sw, %sh3; and.b32 %sc_u, %sc_u, 7;
    shl.b32 %sc_u, %sc_u, 1; add.u32 %sc_u, %sc_u, 1;
    cvt.rn.f32.u32 %sc_f, %sc_u; mul.f32 %dl, %d, %sc_f;

    shl.b32 %idx, %ib, 2; add.u32 %idx, %idx, %l_idx;
    shr.u32 %tmp, %idx, 1; add.u32 %tmp, %tmp, 32;
    cvt.u64.u32 %tmp64, %tmp; add.u64 %ptr, %blk_ptr, %tmp64;
    ld.global.u8 %qh_b, [%ptr];
    and.b32 %tmp, %idx, 1; shl.b32 %tmp, %tmp, 2;
    shr.u32 %nib, %qh_b, %tmp; and.b32 %nib, %nib, 15;
    and.b32 %tmp, %nib, 8; setp.ne.u32 %p_neg, %tmp, 0;
    selp.f32 %delta, 0fbe000000, 0f3e000000, %p_neg;

    cvt.u64.u32 %tmp64, %idx; add.u64 %ptr, %blk_ptr, %tmp64; ld.global.u8 %q_b, [%ptr];
    and.b32 %hi, %nib, 7; shl.b32 %hi, %hi, 8;
    or.b32 %grid_idx, %q_b, %hi;

    cvt.u64.u32 %tmp64, %grid_idx; shl.b64 %tmp64, %tmp64, 3;
    add.u64 %ptr, %tbl_base, 17536; add.u64 %ptr, %ptr, %tmp64; add.u64 %ptr, %ptr, %k64;
    ld.global.s8 %gv_s, [%ptr];
    cvt.rn.f32.s32 %qf, %gv_s; add.f32 %qf, %qf, %delta;
    mul.f32 %wv, %dl, %qf;
    cvt.rn.f16.f32 %out_h, %wv;

    shl.b32 %tmp, %ib, 6; cvt.u64.u32 %tmp64, %tmp;
    add.u64 %ptr, %dst_ptr, %tmp64;
    st.global.b16 [%ptr], %out_h;

    add.u32 %ib, %ib, 1;
    bra L_lb_dqiq1m_ib;
}
"#,
    "\0"
);
