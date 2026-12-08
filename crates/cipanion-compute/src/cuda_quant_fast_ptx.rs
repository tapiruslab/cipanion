//! CUDA PTX kernels for universal hardware `dp4a` decode (`Q8_0`, `Q4_0`, `Q5_0`, `Q5_K`,
//! `IQ4_NL`, `IQ4_XS`, `MXFP4`) and coalesced Tensor Core WMMA FP16 prefill dequantization
//! (`Q4_0`, `Q5_0`, `IQ4_NL`, `Q5_K`, `BF16`).

/// Null-terminated PTX 7.0 module (`sm_70+`) containing 7 `dp4a` decode MatVec kernels and
/// 5 coalesced FP16 dequantizers for batched Tensor Core WMMA prefill.
pub(crate) const CIPANION_QUANT_FAST_CUDA_PTX: &str = concat!(
    r#"
.version 7.0
.target sm_70
.address_size 64

.const .s8 cip_qf_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// ----------------------------------------------------------------------------
// 1. Hardware dp4a.s32.s32 Q8_0 x Q8_1 decode matvec (8 lanes/block = 4 blocks/warp)
//    Q8_0 block = 34 bytes (2-byte aligned, NEVER 4-byte load!).
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q8_0_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %w0, %w1, %acc_b, %shfl_b;
    .reg .s32 %w4, %x4, %dot;
    .reg .b16 %d_h, %dxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %w_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %dx, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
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

    shr.u32 %grp, %lane_id, 3;
    and.b32 %sub, %lane_id, 7;
    shl.b32 %sub4, %sub, 2;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 34;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_q8d_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q8d_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 34;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    mul.lo.u64 %xb_ptr, %tmp64, 36;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;

    ld.global.b16 %d_h, [%blk_ptr];     cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dxh, [%xb_ptr];      cvt.f32.f16 %dx, %dxh;

    add.u64 %w_ptr, %blk_ptr, 2;
    add.u64 %w_ptr, %w_ptr, %sub4_64;
    ld.global.u16 %w0, [%w_ptr];
    ld.global.u16 %w1, [%w_ptr + 2];
    shl.b32 %w1, %w1, 16;
    or.b32 %w4, %w0, %w1;

    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;
    ld.global.s32 %x4, [%xqs_ptr];

    dp4a.s32.s32 %dot, %w4, %x4, 0;
    cvt.rn.f32.s32 %fdot, %dot;
    mul.f32 %tmpf, %d, %dx;
    fma.rn.f32 %acc, %tmpf, %fdot, %acc;

    add.u32 %blk, %blk, 4;
    bra L_q8d_blk;

L_q8d_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 2. Hardware dp4a.u32.s32 Q4_0 x Q8_1 decode matvec (4 lanes/block = 8 blocks/warp)
//    Q4_0 block = 18 bytes (2-byte aligned).
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q4_0_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_sub0, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %w0, %w1, %q4, %qlo, %qhi, %acc_b, %shfl_b;
    .reg .s32 %xlo, %xhi, %dot;
    .reg .b16 %d_h, %dxh, %sxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %w_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %dx, %sx, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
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

    shr.u32 %grp, %lane_id, 2;
    and.b32 %sub, %lane_id, 3;
    shl.b32 %sub4, %sub, 2;
    setp.eq.u32 %p_sub0, %sub, 0;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 18;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_q4d_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4d_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 18;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    mul.lo.u64 %xb_ptr, %tmp64, 36;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;

    ld.global.b16 %d_h, [%blk_ptr];     cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dxh, [%xb_ptr];      cvt.f32.f16 %dx, %dxh;

    add.u64 %w_ptr, %blk_ptr, 2;
    add.u64 %w_ptr, %w_ptr, %sub4_64;
    ld.global.u16 %w0, [%w_ptr];
    ld.global.u16 %w1, [%w_ptr + 2];
    shl.b32 %w1, %w1, 16;
    or.b32 %q4, %w0, %w1;
    and.b32 %qlo, %q4, 0x0f0f0f0f;
    shr.b32 %qhi, %q4, 4;
    and.b32 %qhi, %qhi, 0x0f0f0f0f;

    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;
    ld.global.s32 %xlo, [%xqs_ptr];
    ld.global.s32 %xhi, [%xqs_ptr + 16];

    dp4a.u32.s32 %dot, %qlo, %xlo, 0;
    dp4a.u32.s32 %dot, %qhi, %xhi, %dot;
    cvt.rn.f32.s32 %fdot, %dot;
    mul.f32 %tmpf, %d, %dx;
    fma.rn.f32 %acc, %tmpf, %fdot, %acc;

    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 2];
    @%p_sub0 cvt.f32.f16 %sx, %sxh;
    @%p_sub0 mul.f32 %tmpf, %d, 0fc1000000;
    @%p_sub0 fma.rn.f32 %acc, %tmpf, %sx, %acc;

    add.u32 %blk, %blk, 8;
    bra L_q4d_blk;

L_q4d_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 3. Hardware dp4a.u32.s32 Q5_0 x Q8_1 decode matvec (4 lanes/block = 8 blocks/warp)
//    Q5_0 block = 22 bytes (2-byte aligned).
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q5_0_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_sub0, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %sub4p16, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %w0, %w1, %qh, %hb, %hlo, %hhi, %q4, %qlo, %qhi, %acc_b, %shfl_b;
    .reg .s32 %xlo, %xhi, %dot;
    .reg .b16 %d_h, %dxh, %sxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %w_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %dx, %sx, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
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

    shr.u32 %grp, %lane_id, 2;
    and.b32 %sub, %lane_id, 3;
    shl.b32 %sub4, %sub, 2;
    add.u32 %sub4p16, %sub4, 16;
    setp.eq.u32 %p_sub0, %sub, 0;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 22;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_q5d_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q5d_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 22;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    mul.lo.u64 %xb_ptr, %tmp64, 36;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;

    ld.global.b16 %d_h, [%blk_ptr];     cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dxh, [%xb_ptr];      cvt.f32.f16 %dx, %dxh;

    ld.global.u16 %w0, [%blk_ptr + 2];
    ld.global.u16 %w1, [%blk_ptr + 4];
    shl.b32 %w1, %w1, 16;
    or.b32 %qh, %w0, %w1;

    add.u64 %w_ptr, %blk_ptr, 6;
    add.u64 %w_ptr, %w_ptr, %sub4_64;
    ld.global.u16 %w0, [%w_ptr];
    ld.global.u16 %w1, [%w_ptr + 2];
    shl.b32 %w1, %w1, 16;
    or.b32 %q4, %w0, %w1;

    and.b32 %qlo, %q4, 0x0f0f0f0f;
    shr.u32 %hb, %qh, %sub4;
    and.b32 %hb, %hb, 15;
    mul.lo.u32 %hlo, %hb, 0x02040810;
    and.b32 %hlo, %hlo, 0x10101010;
    or.b32 %qlo, %qlo, %hlo;

    shr.b32 %qhi, %q4, 4;
    and.b32 %qhi, %qhi, 0x0f0f0f0f;
    shr.u32 %hb, %qh, %sub4p16;
    and.b32 %hb, %hb, 15;
    mul.lo.u32 %hhi, %hb, 0x02040810;
    and.b32 %hhi, %hhi, 0x10101010;
    or.b32 %qhi, %qhi, %hhi;

    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;
    ld.global.s32 %xlo, [%xqs_ptr];
    ld.global.s32 %xhi, [%xqs_ptr + 16];

    dp4a.u32.s32 %dot, %qlo, %xlo, 0;
    dp4a.u32.s32 %dot, %qhi, %xhi, %dot;
    cvt.rn.f32.s32 %fdot, %dot;
    mul.f32 %tmpf, %d, %dx;
    fma.rn.f32 %acc, %tmpf, %fdot, %acc;

    @%p_sub0 ld.global.b16 %sxh, [%xb_ptr + 2];
    @%p_sub0 cvt.f32.f16 %sx, %sxh;
    @%p_sub0 mul.f32 %tmpf, %d, 0fc1800000;
    @%p_sub0 fma.rn.f32 %acc, %tmpf, %sx, %acc;

    add.u32 %blk, %blk, 8;
    bra L_q5d_blk;

L_q5d_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 4. Hardware dp4a.u32.s32 Q5_K x Q8_1 decode matvec (8 lanes/superblock = 4 superblocks/warp)
//    Q5_K block = 176 bytes (4-byte aligned).
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_q5_k_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_sub0, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp_u32, %qh4, %q4, %qlo, %qhi, %hlo, %hhi, %acc_b, %shfl_b;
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
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;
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
    mul.lo.u64 %row_off, %row_off, 176;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_q5kd_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q5kd_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 176;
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
    ld.global.u32 %qh4, [%qs_ptr];
    add.u64 %qs_ptr, %blk_ptr, 48;
    add.u64 %qs_ptr, %qs_ptr, %sub4_64;

    // Chunk 0 (sub-blocks 0, 1)
    and.b32 %sc1, %u0, 63; and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u32 %q4, [%qs_ptr];
    and.b32 %hlo, %qh4, 0x01010101; shl.b32 %hlo, %hlo, 4;
    and.b32 %hhi, %qh4, 0x02020202; shl.b32 %hhi, %hhi, 3;
    and.b32 %qlo, %q4, 0x0f0f0f0f; or.b32 %qlo, %qlo, %hlo;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f; or.b32 %qhi, %qhi, %hhi;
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
    and.b32 %hlo, %qh4, 0x04040404; shl.b32 %hlo, %hlo, 2;
    and.b32 %hhi, %qh4, 0x08080808; shl.b32 %hhi, %hhi, 1;
    and.b32 %qlo, %q4, 0x0f0f0f0f; or.b32 %qlo, %qlo, %hlo;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f; or.b32 %qhi, %qhi, %hhi;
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
    and.b32 %hlo, %qh4, 0x10101010;
    and.b32 %hhi, %qh4, 0x20202020; shr.b32 %hhi, %hhi, 1;
    and.b32 %qlo, %q4, 0x0f0f0f0f; or.b32 %qlo, %qlo, %hlo;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f; or.b32 %qhi, %qhi, %hhi;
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
    and.b32 %hlo, %qh4, 0x40404040; shr.b32 %hlo, %hlo, 2;
    and.b32 %hhi, %qh4, 0x80808080; shr.b32 %hhi, %hhi, 3;
    and.b32 %qlo, %q4, 0x0f0f0f0f; or.b32 %qlo, %qlo, %hlo;
    shr.b32 %qhi, %q4, 4; and.b32 %qhi, %qhi, 0x0f0f0f0f; or.b32 %qhi, %qhi, %hhi;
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
    bra L_q5kd_blk;

L_q5kd_reduce:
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

// ----------------------------------------------------------------------------
// 5. Hardware dp4a.s32.s32 IQ4_NL x Q8_1 decode matvec (4 lanes/block = 8 blocks/warp)
//    Uses register-resident prmt.b32 LUT decode; IQ4_NL block = 18 bytes (2-byte aligned).
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq4_nl_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %w0, %w1, %q4, %qn, %sel, %vlo, %vhi, %m, %nm, %t0, %t1, %t2, %t3, %acc_b, %shfl_b;
    .reg .u32 %lut_lo0, %lut_lo1, %lut_hi0, %lut_hi1;
    .reg .s32 %wlo, %whi, %xlo, %xhi, %dot;
    .reg .b16 %d_h, %dxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %w_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %dx, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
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

    shr.u32 %grp, %lane_id, 2;
    and.b32 %sub, %lane_id, 3;
    shl.b32 %sub4, %sub, 2;

    mov.u32 %lut_lo0, 0xBFAD9881;
    mov.u32 %lut_lo1, 0xF6EADDCF;
    mov.u32 %lut_hi0, 0x26190D01;
    mov.u32 %lut_hi1, 0x71594535;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 18;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_iq4nld_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_iq4nld_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 18;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    mul.lo.u64 %xb_ptr, %tmp64, 36;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;

    ld.global.b16 %d_h, [%blk_ptr];     cvt.f32.f16 %d, %d_h;
    ld.global.b16 %dxh, [%xb_ptr];      cvt.f32.f16 %dx, %dxh;

    add.u64 %w_ptr, %blk_ptr, 2;
    add.u64 %w_ptr, %w_ptr, %sub4_64;
    ld.global.u16 %w0, [%w_ptr];
    ld.global.u16 %w1, [%w_ptr + 2];
    shl.b32 %w1, %w1, 16;
    or.b32 %q4, %w0, %w1;

    // Low 4 nibbles -> signed i8 wlo
    and.b32 %qn, %q4, 0x0f0f0f0f;
    and.b32 %sel, %qn, 7;
    shr.u32 %t1, %qn, 4;  and.b32 %t1, %t1, 0x70;   or.b32 %sel, %sel, %t1;
    shr.u32 %t2, %qn, 8;  and.b32 %t2, %t2, 0x700;  or.b32 %sel, %sel, %t2;
    shr.u32 %t3, %qn, 12; and.b32 %t3, %t3, 0x7000; or.b32 %sel, %sel, %t3;
    prmt.b32 %vlo, %lut_lo0, %lut_lo1, %sel;
    prmt.b32 %vhi, %lut_hi0, %lut_hi1, %sel;
    and.b32 %m, %qn, 0x08080808; shr.u32 %m, %m, 3; mul.lo.u32 %m, %m, 255;
    not.b32 %nm, %m;
    and.b32 %t0, %vhi, %m; and.b32 %t1, %vlo, %nm; or.b32 %wlo, %t0, %t1;

    // High 4 nibbles -> signed i8 whi
    shr.u32 %qn, %q4, 4; and.b32 %qn, %qn, 0x0f0f0f0f;
    and.b32 %sel, %qn, 7;
    shr.u32 %t1, %qn, 4;  and.b32 %t1, %t1, 0x70;   or.b32 %sel, %sel, %t1;
    shr.u32 %t2, %qn, 8;  and.b32 %t2, %t2, 0x700;  or.b32 %sel, %sel, %t2;
    shr.u32 %t3, %qn, 12; and.b32 %t3, %t3, 0x7000; or.b32 %sel, %sel, %t3;
    prmt.b32 %vlo, %lut_lo0, %lut_lo1, %sel;
    prmt.b32 %vhi, %lut_hi0, %lut_hi1, %sel;
    and.b32 %m, %qn, 0x08080808; shr.u32 %m, %m, 3; mul.lo.u32 %m, %m, 255;
    not.b32 %nm, %m;
    and.b32 %t0, %vhi, %m; and.b32 %t1, %vlo, %nm; or.b32 %whi, %t0, %t1;

    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;
    ld.global.s32 %xlo, [%xqs_ptr];
    ld.global.s32 %xhi, [%xqs_ptr + 16];

    dp4a.s32.s32 %dot, %wlo, %xlo, 0;
    dp4a.s32.s32 %dot, %whi, %xhi, %dot;
    cvt.rn.f32.s32 %fdot, %dot;
    mul.f32 %tmpf, %d, %dx;
    fma.rn.f32 %acc, %tmpf, %fdot, %acc;

    add.u32 %blk, %blk, 8;
    bra L_iq4nld_blk;

L_iq4nld_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 6. Hardware dp4a.s32.s32 IQ4_XS x Q8_1 decode matvec (1 warp = 1 superblock, coalesced!)
//    IQ4_XS block = 136 bytes (4-byte aligned): ib=0..7, 4 lanes/sub-block.
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_iq4_xs_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %ib, %sub, %sub4, %ib4, %ib2, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %sh_u32, %sl_u32, %ls_lo, %ls_hi, %ls, %q4, %qn, %sel, %vlo, %vhi, %m, %nm, %t0, %t1, %t2, %t3, %acc_b, %shfl_b;
    .reg .u32 %lut_lo0, %lut_lo1, %lut_hi0, %lut_hi1;
    .reg .s32 %ls_s32, %wlo, %whi, %xlo, %xhi, %dot;
    .reg .u16 %sh_u16;
    .reg .b16 %d_h, %dxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %q_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %q_off64, %sub4_64, %ib64;
    .reg .f32 %acc, %d, %ls_f, %dl, %dx, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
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

    shr.u32 %ib, %lane_id, 2;
    and.b32 %sub, %lane_id, 3;
    shl.b32 %sub4, %sub, 2;
    shl.b32 %ib4, %ib, 2;
    shl.b32 %ib2, %ib, 1;

    mov.u32 %lut_lo0, 0xBFAD9881;
    mov.u32 %lut_lo1, 0xF6EADDCF;
    mov.u32 %lut_hi0, 0x26190D01;
    mov.u32 %lut_hi1, 0x71594535;

    shr.u32 %n_blocks, %cols, 8;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    cvt.u64.u32 %ib64, %ib;
    shl.b32 %t0, %ib, 4;
    add.u32 %t0, %t0, %sub4;
    add.u32 %t0, %t0, 8;
    cvt.u64.u32 %q_off64, %t0;

    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 136;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_iq4xsd_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_iq4xsd_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 136;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.u16 %sh_u16, [%blk_ptr + 2];
    cvt.u32.u16 %sh_u32, %sh_u16;
    ld.global.u32 %sl_u32, [%blk_ptr + 4];

    shr.u32 %ls_lo, %sl_u32, %ib4;
    and.b32 %ls_lo, %ls_lo, 15;
    shr.u32 %ls_hi, %sh_u32, %ib2;
    and.b32 %ls_hi, %ls_hi, 3;
    shl.b32 %ls_hi, %ls_hi, 4;
    or.b32 %ls, %ls_lo, %ls_hi;
    mov.b32 %ls_s32, %ls;
    sub.s32 %ls_s32, %ls_s32, 32;
    cvt.rn.f32.s32 %ls_f, %ls_s32;
    mul.f32 %dl, %d, %ls_f;

    add.u64 %q_ptr, %blk_ptr, %q_off64;
    ld.global.u32 %q4, [%q_ptr];

    // Low 4 nibbles -> signed i8 wlo
    and.b32 %qn, %q4, 0x0f0f0f0f;
    and.b32 %sel, %qn, 7;
    shr.u32 %t1, %qn, 4;  and.b32 %t1, %t1, 0x70;   or.b32 %sel, %sel, %t1;
    shr.u32 %t2, %qn, 8;  and.b32 %t2, %t2, 0x700;  or.b32 %sel, %sel, %t2;
    shr.u32 %t3, %qn, 12; and.b32 %t3, %t3, 0x7000; or.b32 %sel, %sel, %t3;
    prmt.b32 %vlo, %lut_lo0, %lut_lo1, %sel;
    prmt.b32 %vhi, %lut_hi0, %lut_hi1, %sel;
    and.b32 %m, %qn, 0x08080808; shr.u32 %m, %m, 3; mul.lo.u32 %m, %m, 255;
    not.b32 %nm, %m;
    and.b32 %t0, %vhi, %m; and.b32 %t1, %vlo, %nm; or.b32 %wlo, %t0, %t1;

    // High 4 nibbles -> signed i8 whi
    shr.u32 %qn, %q4, 4; and.b32 %qn, %qn, 0x0f0f0f0f;
    and.b32 %sel, %qn, 7;
    shr.u32 %t1, %qn, 4;  and.b32 %t1, %t1, 0x70;   or.b32 %sel, %sel, %t1;
    shr.u32 %t2, %qn, 8;  and.b32 %t2, %t2, 0x700;  or.b32 %sel, %sel, %t2;
    shr.u32 %t3, %qn, 12; and.b32 %t3, %t3, 0x7000; or.b32 %sel, %sel, %t3;
    prmt.b32 %vlo, %lut_lo0, %lut_lo1, %sel;
    prmt.b32 %vhi, %lut_hi0, %lut_hi1, %sel;
    and.b32 %m, %qn, 0x08080808; shr.u32 %m, %m, 3; mul.lo.u32 %m, %m, 255;
    not.b32 %nm, %m;
    and.b32 %t0, %vhi, %m; and.b32 %t1, %vlo, %nm; or.b32 %whi, %t0, %t1;

    shl.b64 %tmp64, %tmp64, 3;
    add.u64 %tmp64, %tmp64, %ib64;
    mul.lo.u64 %xb_ptr, %tmp64, 36;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;
    ld.global.b16 %dxh, [%xb_ptr];
    cvt.f32.f16 %dx, %dxh;

    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;
    ld.global.s32 %xlo, [%xqs_ptr];
    ld.global.s32 %xhi, [%xqs_ptr + 16];

    dp4a.s32.s32 %dot, %wlo, %xlo, 0;
    dp4a.s32.s32 %dot, %whi, %xhi, %dot;
    cvt.rn.f32.s32 %fdot, %dot;
    mul.f32 %tmpf, %dl, %dx;
    fma.rn.f32 %acc, %tmpf, %fdot, %acc;

    add.u32 %blk, %blk, 1;
    bra L_iq4xsd_blk;

L_iq4xsd_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 7. Hardware dp4a.s32.s32 MXFP4 x Q8_1 decode matvec (4 lanes/block = 8 blocks/warp)
//    MXFP4 block = 17 bytes (1-BYTE ALIGNED! Uses byte loads ONLY on weights).
// ----------------------------------------------------------------------------
.visible .entry cipanion_matvec_mxfp4_dp4a(
    .param .u64 param_w,
    .param .u64 param_xq8,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_z, %p_ff, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %grp, %sub, %sub4, %row, %rows, %cols, %n_blocks, %blk;
    .reg .u32 %exp_b, %d_bits, %b0, %b1, %b2, %b3, %q4, %qn, %sel, %vlo, %vhi, %m, %nm, %t0, %t1, %t2, %t3, %acc_b, %shfl_b;
    .reg .u32 %lut_lo0, %lut_lo1, %lut_hi0, %lut_hi1;
    .reg .s32 %wlo, %whi, %xlo, %xhi, %dot;
    .reg .b16 %dxh;
    .reg .u64 %w_base, %xq8_base, %y_base, %row_off, %blk_ptr, %w_ptr, %xb_ptr, %xqs_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %sub4_64;
    .reg .f32 %acc, %d, %dx, %fdot, %tmpf, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %xq8_base, [param_xq8];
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

    shr.u32 %grp, %lane_id, 2;
    and.b32 %sub, %lane_id, 3;
    shl.b32 %sub4, %sub, 2;

    mov.u32 %lut_lo0, 0x03020100;
    mov.u32 %lut_lo1, 0x0C080604;
    mov.u32 %lut_hi0, 0xFDFEFF00;
    mov.u32 %lut_hi1, 0xF4F8FAFC;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %sub4_64, %sub4;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 17;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %grp;

L_mxfp4d_blk:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_mxfp4d_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %blk_ptr, %tmp64, 17;
    add.u64 %blk_ptr, %w_base, %blk_ptr;

    mul.lo.u64 %xb_ptr, %tmp64, 36;
    add.u64 %xb_ptr, %xq8_base, %xb_ptr;

    ld.global.u8 %exp_b, [%blk_ptr];
    setp.eq.u32 %p_z, %exp_b, 0;
    setp.eq.u32 %p_ff, %exp_b, 255;
    shl.b32 %d_bits, %exp_b, 23;
    selp.b32 %d_bits, 4194304, %d_bits, %p_z;
    selp.b32 %d_bits, 0, %d_bits, %p_ff;
    mov.b32 %d, %d_bits;
    mul.f32 %d, %d, 0f3f000000;

    ld.global.b16 %dxh, [%xb_ptr];
    cvt.f32.f16 %dx, %dxh;

    add.u64 %w_ptr, %blk_ptr, 1;
    add.u64 %w_ptr, %w_ptr, %sub4_64;
    ld.global.u8 %b0, [%w_ptr];
    ld.global.u8 %b1, [%w_ptr + 1];
    ld.global.u8 %b2, [%w_ptr + 2];
    ld.global.u8 %b3, [%w_ptr + 3];
    shl.b32 %b1, %b1, 8;
    shl.b32 %b2, %b2, 16;
    shl.b32 %b3, %b3, 24;
    or.b32 %q4, %b0, %b1;
    or.b32 %q4, %q4, %b2;
    or.b32 %q4, %q4, %b3;

    // Low 4 nibbles -> signed i8 (2 * E2M1)
    and.b32 %qn, %q4, 0x0f0f0f0f;
    and.b32 %sel, %qn, 7;
    shr.u32 %t1, %qn, 4;  and.b32 %t1, %t1, 0x70;   or.b32 %sel, %sel, %t1;
    shr.u32 %t2, %qn, 8;  and.b32 %t2, %t2, 0x700;  or.b32 %sel, %sel, %t2;
    shr.u32 %t3, %qn, 12; and.b32 %t3, %t3, 0x7000; or.b32 %sel, %sel, %t3;
    prmt.b32 %vlo, %lut_lo0, %lut_lo1, %sel;
    prmt.b32 %vhi, %lut_hi0, %lut_hi1, %sel;
    and.b32 %m, %qn, 0x08080808; shr.u32 %m, %m, 3; mul.lo.u32 %m, %m, 255;
    not.b32 %nm, %m;
    and.b32 %t0, %vhi, %m; and.b32 %t1, %vlo, %nm; or.b32 %wlo, %t0, %t1;

    // High 4 nibbles -> signed i8 (2 * E2M1)
    shr.u32 %qn, %q4, 4; and.b32 %qn, %qn, 0x0f0f0f0f;
    and.b32 %sel, %qn, 7;
    shr.u32 %t1, %qn, 4;  and.b32 %t1, %t1, 0x70;   or.b32 %sel, %sel, %t1;
    shr.u32 %t2, %qn, 8;  and.b32 %t2, %t2, 0x700;  or.b32 %sel, %sel, %t2;
    shr.u32 %t3, %qn, 12; and.b32 %t3, %t3, 0x7000; or.b32 %sel, %sel, %t3;
    prmt.b32 %vlo, %lut_lo0, %lut_lo1, %sel;
    prmt.b32 %vhi, %lut_hi0, %lut_hi1, %sel;
    and.b32 %m, %qn, 0x08080808; shr.u32 %m, %m, 3; mul.lo.u32 %m, %m, 255;
    not.b32 %nm, %m;
    and.b32 %t0, %vhi, %m; and.b32 %t1, %vlo, %nm; or.b32 %whi, %t0, %t1;

    add.u64 %xqs_ptr, %xb_ptr, 4;
    add.u64 %xqs_ptr, %xqs_ptr, %sub4_64;
    ld.global.s32 %xlo, [%xqs_ptr];
    ld.global.s32 %xhi, [%xqs_ptr + 16];

    dp4a.s32.s32 %dot, %wlo, %xlo, 0;
    dp4a.s32.s32 %dot, %whi, %xhi, %dot;
    cvt.rn.f32.s32 %fdot, %dot;
    mul.f32 %tmpf, %d, %dx;
    fma.rn.f32 %acc, %tmpf, %fdot, %acc;

    add.u32 %blk, %blk, 8;
    bra L_mxfp4d_blk;

L_mxfp4d_reduce:
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;
    shl.b64 %y_ptr, %row64, 2;
    add.u64 %y_ptr, %y_base, %y_ptr;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

// ----------------------------------------------------------------------------
// 8. Coalesced Q4_0 -> FP16 dequantizer (4 warps/CTA = 4 32-elem blocks/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_dequant_q4_0_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %tmp, %byte_idx, %shift, %qbyte;
    .reg .s32 %qi;
    .reg .b16 %d_h, %h_out;
    .reg .u64 %src, %dst, %blk_ptr, %q_ptr, %dst_ptr, %tmp64, %lane64, %byte_idx64;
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
    mul.lo.u64 %blk_ptr, %tmp64, 18;
    add.u64 %blk_ptr, %src, %blk_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    and.b32 %byte_idx, %lane, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane, 4;
    shl.b32 %shift, %shift, 2;

    add.u64 %q_ptr, %blk_ptr, 2;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %qbyte, %qbyte, %shift;
    and.b32 %qbyte, %qbyte, 15;
    mov.b32 %qi, %qbyte;
    sub.s32 %qi, %qi, 8;
    cvt.rn.f32.s32 %qf, %qi;
    mul.f32 %w, %d, %qf;
    cvt.rn.f16.f32 %h_out, %w;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 6;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;
    st.global.b16 [%dst_ptr], %h_out;
    ret;
}

// ----------------------------------------------------------------------------
// 9. Coalesced Q5_0 -> FP16 dequantizer (4 warps/CTA = 4 32-elem blocks/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_dequant_q5_0_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %tmp, %byte_idx, %shift, %qh0, %qh1, %qh, %xh, %qbyte;
    .reg .s32 %qi;
    .reg .b16 %d_h, %h_out;
    .reg .u64 %src, %dst, %blk_ptr, %q_ptr, %dst_ptr, %tmp64, %lane64, %byte_idx64;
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
    mul.lo.u64 %blk_ptr, %tmp64, 22;
    add.u64 %blk_ptr, %src, %blk_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;
    ld.global.u16 %qh0, [%blk_ptr + 2];
    ld.global.u16 %qh1, [%blk_ptr + 4];
    shl.b32 %qh1, %qh1, 16;
    or.b32 %qh, %qh0, %qh1;
    shr.u32 %xh, %qh, %lane;
    and.b32 %xh, %xh, 1;
    shl.b32 %xh, %xh, 4;

    and.b32 %byte_idx, %lane, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane, 4;
    shl.b32 %shift, %shift, 2;

    add.u64 %q_ptr, %blk_ptr, 6;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %qbyte, %qbyte, %shift;
    and.b32 %qbyte, %qbyte, 15;
    or.b32 %qbyte, %qbyte, %xh;
    mov.b32 %qi, %qbyte;
    sub.s32 %qi, %qi, 16;
    cvt.rn.f32.s32 %qf, %qi;
    mul.f32 %w, %d, %qf;
    cvt.rn.f16.f32 %h_out, %w;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 6;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;
    st.global.b16 [%dst_ptr], %h_out;
    ret;
}

// ----------------------------------------------------------------------------
// 10. Coalesced IQ4_NL -> FP16 dequantizer (4 warps/CTA = 4 32-elem blocks/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_dequant_iq4_nl_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %tmp, %byte_idx, %shift, %qbyte, %nib;
    .reg .s32 %kval_s32;
    .reg .b16 %d_h, %h_out;
    .reg .u64 %src, %dst, %blk_ptr, %q_ptr, %lut_base, %lut_ptr, %dst_ptr, %tmp64, %lane64, %byte_idx64;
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
    mul.lo.u64 %blk_ptr, %tmp64, 18;
    add.u64 %blk_ptr, %src, %blk_ptr;

    ld.global.b16 %d_h, [%blk_ptr];
    cvt.f32.f16 %d, %d_h;

    and.b32 %byte_idx, %lane, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane, 4;
    shl.b32 %shift, %shift, 2;
    mov.u64 %lut_base, cip_qf_kvalues_iq4nl;

    add.u64 %q_ptr, %blk_ptr, 2;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %nib, %qbyte, %shift;
    and.b32 %nib, %nib, 15;
    cvt.u64.u32 %lane64, %nib;
    add.u64 %lut_ptr, %lut_base, %lane64;
    ld.const.s8 %kval_s32, [%lut_ptr];
    cvt.rn.f32.s32 %qf, %kval_s32;
    mul.f32 %w, %d, %qf;
    cvt.rn.f16.f32 %h_out, %w;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %dst_ptr, %tmp64, 6;
    shl.b64 %tmp64, %lane64, 1;
    add.u64 %dst_ptr, %dst_ptr, %tmp64;
    add.u64 %dst_ptr, %dst, %dst_ptr;
    st.global.b16 [%dst_ptr], %h_out;
    ret;
}

// ----------------------------------------------------------------------------
// 11. Coalesced Q5_K -> FP16 dequantizer (4 warps/CTA = 4 256-elem blocks/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_dequant_q5_k_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %u0, %u1, %u2, %sc1, %m1, %sc2, %m2, %tmp, %qh_byte, %qbyte, %q_lo, %q_hi, %hb;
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
    mul.lo.u64 %blk_ptr, %tmp64, 176;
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
    add.u64 %tmp64, %blk_ptr, 16;
    add.u64 %tmp64, %tmp64, %lane64;
    ld.global.u8 %qh_byte, [%tmp64];
    add.u64 %qs_ptr, %blk_ptr, 48;
    add.u64 %qs_ptr, %qs_ptr, %lane64;

    // Chunk 0 (is=0,1)
    and.b32 %sc1, %u0, 63; and.b32 %m1, %u1, 63;
    shr.b32 %sc2, %u0, 8; and.b32 %sc2, %sc2, 63;
    shr.b32 %m2, %u1, 8; and.b32 %m2, %m2, 63;
    cvt.rn.f32.u32 %d1, %sc1; mul.f32 %d1, %d, %d1; cvt.rn.f32.u32 %min1, %m1; mul.f32 %min1, %dmin, %min1;
    cvt.rn.f32.u32 %d2, %sc2; mul.f32 %d2, %d, %d2; cvt.rn.f32.u32 %min2, %m2; mul.f32 %min2, %dmin, %min2;
    ld.global.u8 %qbyte, [%qs_ptr];
    and.b32 %hb, %qh_byte, 1; shl.b32 %hb, %hb, 4; and.b32 %q_lo, %qbyte, 15; or.b32 %q_lo, %q_lo, %hb;
    and.b32 %hb, %qh_byte, 2; shl.b32 %hb, %hb, 3; shr.b32 %q_hi, %qbyte, 4;  or.b32 %q_hi, %q_hi, %hb;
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
    and.b32 %hb, %qh_byte, 4; shl.b32 %hb, %hb, 2; and.b32 %q_lo, %qbyte, 15; or.b32 %q_lo, %q_lo, %hb;
    and.b32 %hb, %qh_byte, 8; shl.b32 %hb, %hb, 1; shr.b32 %q_hi, %qbyte, 4;  or.b32 %q_hi, %q_hi, %hb;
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
    and.b32 %hb, %qh_byte, 16; and.b32 %q_lo, %qbyte, 15; or.b32 %q_lo, %q_lo, %hb;
    and.b32 %hb, %qh_byte, 32; shr.b32 %hb, %hb, 1; shr.b32 %q_hi, %qbyte, 4; or.b32 %q_hi, %q_hi, %hb;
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
    and.b32 %hb, %qh_byte, 64;  shr.b32 %hb, %hb, 2; and.b32 %q_lo, %qbyte, 15; or.b32 %q_lo, %q_lo, %hb;
    and.b32 %hb, %qh_byte, 128; shr.b32 %hb, %hb, 3; shr.b32 %q_hi, %qbyte, 4;  or.b32 %q_hi, %q_hi, %hb;
    cvt.rn.f32.u32 %q1f, %q_lo; cvt.rn.f32.u32 %q2f, %q_hi;
    mul.f32 %w1, %d1, %q1f; sub.f32 %w1, %w1, %min1; cvt.rn.f16.f32 %h1, %w1; st.global.b16 [%dst_ptr + 384], %h1;
    mul.f32 %w2, %d2, %q2f; sub.f32 %w2, %w2, %min2; cvt.rn.f16.f32 %h2, %w2; st.global.b16 [%dst_ptr + 448], %h2;
    ret;
}

// ----------------------------------------------------------------------------
// 12. Coalesced BF16 -> FP16 converter (4 warps/CTA = 4 32-elem blocks/CTA)
// ----------------------------------------------------------------------------
.visible .entry cipanion_dequant_bf16_to_f16(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u32 param_total_blocks
)
{
    .reg .pred %p_oob;
    .reg .u32 %blk, %lane, %total_blocks, %tmp, %bf_u32, %f32_bits;
    .reg .b16 %h_out;
    .reg .u64 %src, %dst, %off64, %src_ptr, %dst_ptr;
    .reg .f32 %w;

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

    shl.b32 %tmp, %blk, 5;
    add.u32 %tmp, %tmp, %lane;
    cvt.u64.u32 %off64, %tmp;
    shl.b64 %off64, %off64, 1;
    add.u64 %src_ptr, %src, %off64;
    add.u64 %dst_ptr, %dst, %off64;

    ld.global.u16 %bf_u32, [%src_ptr];
    shl.b32 %f32_bits, %bf_u32, 16;
    mov.b32 %w, %f32_bits;
    cvt.rn.f16.f32 %h_out, %w;
    st.global.b16 [%dst_ptr], %h_out;
    ret;
}
"#,
    "\0"
);
