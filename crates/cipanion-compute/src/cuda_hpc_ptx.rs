//! CUDA PTX 7.0 (`sm_70+`) kernels for Workstation/HPC & GPU-Resident Acceleration:
//! - Fused `RMSNorm + Q8_1`, `ResidualAdd + RMSNorm + Q8_1`, and `SwiGLU + Q8_1`
//! - Parallel 2-stage In-Graph GPU `Argmax` over FP32 vocabulary logits
//! - GPU-resident 4-bit `Q4_0` & Walsh-Hadamard `TurboQuant` (`H_32`) KV-Cache & FlashAttention kernels.

/// Null-terminated PTX 7.0 module (`sm_70+`) loaded into [`crate::cuda::CudaAccelerator`] at init.
pub(crate) const CIPANION_HPC_CUDA_PTX: &str = concat!(
    r#"
.version 7.0
.target sm_70
.address_size 64

// ----------------------------------------------------------------------------
// 1. Fused Single-Row RMSNorm + Q8_1 Block Quantization (`grid=1, block=256`, `dim % 32 == 0`)
//    Computes `normed[i] = x[i] * inv_rms * w[i]` and writes 36B Q8_1 blocks to `q8_out`.
// ----------------------------------------------------------------------------
.visible .entry cipanion_rmsnorm_q8_1_f32(
    .param .u64 param_normed,
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u64 param_q8_out,
    .param .u32 param_dim,
    .param .f32 param_eps
)
{
    .shared .align 4 .f32 smem_r[8];
    .reg .pred %p_loop, %p_l0, %p_w0, %p_wloop, %p_blk, %p_nz;
    .reg .u32 %r_tid, %warp, %lane, %dim, %i, %k, %n_blocks, %blk, %idx, %shfl_b, %f_b;
    .reg .s32 %qi, %qsum, %shfl_s;
    .reg .b16 %dh, %sh;
    .reg .u64 %normed, %x_base, %w_base, %q8_base, %smem_base, %tmp64, %ptr;
    .reg .f32 %eps, %acc, %xv, %wv, %shfl_v, %inv_rms, %dim_f;
    .reg .f32 %val, %amax, %d, %inv_d, %qf, %fsum, %s;

    ld.param.u64 %normed, [param_normed];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %q8_base, [param_q8_out];
    ld.param.u32 %dim, [param_dim];
    ld.param.f32 %eps, [param_eps];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u64 %smem_base, smem_r;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %r_tid;
L_rnq_sum:
    setp.lt.u32 %p_loop, %i, %dim;
    @!%p_loop bra L_rnq_wred;
    cvt.u64.u32 %tmp64, %i; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%ptr];
    fma.rn.f32 %acc, %xv, %xv, %acc;
    add.u32 %i, %i, 256;
    bra L_rnq_sum;

L_rnq_wred:
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %smem_base, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %acc;

    bar.sync 0;
    setp.eq.u32 %p_w0, %r_tid, 0;
    @!%p_w0 bra L_rnq_sync2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %k, 0;
L_rnq_sred:
    setp.lt.u32 %p_wloop, %k, 8;
    @!%p_wloop bra L_rnq_inv;
    cvt.u64.u32 %tmp64, %k; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %smem_base, %tmp64;
    ld.shared.f32 %xv, [%ptr];
    add.f32 %acc, %acc, %xv;
    add.u32 %k, %k, 1;
    bra L_rnq_sred;

L_rnq_inv:
    cvt.rn.f32.u32 %dim_f, %dim;
    div.rn.f32 %acc, %acc, %dim_f;
    add.f32 %acc, %acc, %eps;
    rsqrt.approx.f32 %inv_rms, %acc;
    st.shared.f32 [%smem_base], %inv_rms;

L_rnq_sync2:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [%smem_base];

    shr.u32 %n_blocks, %dim, 5;
    mov.u32 %blk, %warp;
    setp.eq.u32 %p_l0, %lane, 0;

L_rnq_blk:
    setp.lt.u32 %p_blk, %blk, %n_blocks;
    @!%p_blk ret;

    shl.b32 %idx, %blk, 5;
    add.u32 %idx, %idx, %lane;
    cvt.u64.u32 %tmp64, %idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %x_base, %tmp64; ld.global.f32 %xv, [%ptr];
    add.u64 %ptr, %w_base, %tmp64; ld.global.f32 %wv, [%ptr];
    mul.f32 %val, %xv, %inv_rms;
    mul.f32 %val, %val, %wv;
    add.u64 %ptr, %normed, %tmp64; st.global.f32 [%ptr], %val;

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

    cvt.u64.u32 %tmp64, %blk; mul.lo.u64 %tmp64, %tmp64, 36; add.u64 %ptr, %q8_base, %tmp64;
    cvt.u64.u32 %tmp64, %lane; add.u64 %tmp64, %ptr, %tmp64;
    st.global.s8 [%tmp64 + 4], %qi;

    mov.s32 %qsum, %qi;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;

    @%p_l0 cvt.rn.f32.s32 %fsum, %qsum;
    @%p_l0 mul.f32 %s, %d, %fsum;
    @%p_l0 cvt.rn.f16.f32 %dh, %d;
    @%p_l0 cvt.rn.f16.f32 %sh, %s;
    @%p_l0 st.global.b16 [%ptr], %dh;
    @%p_l0 st.global.b16 [%ptr + 2], %sh;

    add.u32 %blk, %blk, 8;
    bra L_rnq_blk;
}

// ----------------------------------------------------------------------------
// 2. Fused ResidualAdd + Single-Row RMSNorm + Q8_1 Quantization (`grid=1, block=256`, `dim % 32 == 0`)
//    Updates `hidden[i] += resid[i]`, writes `normed` & `q8_out` cleanly in 1 launch (replaces 3 kernels).
// ----------------------------------------------------------------------------
.visible .entry cipanion_add_rmsnorm_q8_1_f32(
    .param .u64 param_hidden,
    .param .u64 param_resid,
    .param .u64 param_w,
    .param .u64 param_normed,
    .param .u64 param_q8_out,
    .param .u32 param_dim,
    .param .f32 param_eps
)
{
    .shared .align 4 .f32 smem_r[8];
    .reg .pred %p_loop, %p_l0, %p_w0, %p_wloop, %p_blk, %p_nz;
    .reg .u32 %r_tid, %warp, %lane, %dim, %i, %k, %n_blocks, %blk, %idx, %shfl_b, %f_b;
    .reg .s32 %qi, %qsum, %shfl_s;
    .reg .b16 %dh, %sh;
    .reg .u64 %hidden, %resid, %w_base, %normed, %q8_base, %smem_base, %tmp64, %ptr;
    .reg .f32 %eps, %acc, %hv, %rv, %wv, %shfl_v, %inv_rms, %dim_f;
    .reg .f32 %val, %amax, %d, %inv_d, %qf, %fsum, %s;

    ld.param.u64 %hidden, [param_hidden];
    ld.param.u64 %resid, [param_resid];
    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %normed, [param_normed];
    ld.param.u64 %q8_base, [param_q8_out];
    ld.param.u32 %dim, [param_dim];
    ld.param.f32 %eps, [param_eps];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u64 %smem_base, smem_r;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %r_tid;
L_arnq_sum:
    setp.lt.u32 %p_loop, %i, %dim;
    @!%p_loop bra L_arnq_wred;
    cvt.u64.u32 %tmp64, %i; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %hidden, %tmp64; ld.global.f32 %hv, [%ptr];
    add.u64 %ptr, %resid, %tmp64; ld.global.f32 %rv, [%ptr];
    add.f32 %hv, %hv, %rv;
    add.u64 %ptr, %hidden, %tmp64; st.global.f32 [%ptr], %hv;
    fma.rn.f32 %acc, %hv, %hv, %acc;
    add.u32 %i, %i, 256;
    bra L_arnq_sum;

L_arnq_wred:
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;
    mov.b32 %f_b, %acc; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %smem_base, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %acc;

    bar.sync 0;
    setp.eq.u32 %p_w0, %r_tid, 0;
    @!%p_w0 bra L_arnq_sync2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %k, 0;
L_arnq_sred:
    setp.lt.u32 %p_wloop, %k, 8;
    @!%p_wloop bra L_arnq_inv;
    cvt.u64.u32 %tmp64, %k; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %smem_base, %tmp64;
    ld.shared.f32 %hv, [%ptr];
    add.f32 %acc, %acc, %hv;
    add.u32 %k, %k, 1;
    bra L_arnq_sred;

L_arnq_inv:
    cvt.rn.f32.u32 %dim_f, %dim;
    div.rn.f32 %acc, %acc, %dim_f;
    add.f32 %acc, %acc, %eps;
    rsqrt.approx.f32 %inv_rms, %acc;
    st.shared.f32 [%smem_base], %inv_rms;

L_arnq_sync2:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [%smem_base];

    shr.u32 %n_blocks, %dim, 5;
    mov.u32 %blk, %warp;
    setp.eq.u32 %p_l0, %lane, 0;

L_arnq_blk:
    setp.lt.u32 %p_blk, %blk, %n_blocks;
    @!%p_blk ret;

    shl.b32 %idx, %blk, 5;
    add.u32 %idx, %idx, %lane;
    cvt.u64.u32 %tmp64, %idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %hidden, %tmp64; ld.global.f32 %hv, [%ptr];
    add.u64 %ptr, %w_base, %tmp64; ld.global.f32 %wv, [%ptr];
    mul.f32 %val, %hv, %inv_rms;
    mul.f32 %val, %val, %wv;
    add.u64 %ptr, %normed, %tmp64; st.global.f32 [%ptr], %val;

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

    cvt.u64.u32 %tmp64, %blk; mul.lo.u64 %tmp64, %tmp64, 36; add.u64 %ptr, %q8_base, %tmp64;
    cvt.u64.u32 %tmp64, %lane; add.u64 %tmp64, %ptr, %tmp64;
    st.global.s8 [%tmp64 + 4], %qi;

    mov.s32 %qsum, %qi;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 16, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 8, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 4, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 2, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;
    mov.b32 %f_b, %qsum; shfl.sync.bfly.b32 %shfl_b, %f_b, 1, 31, 0xffffffff; mov.b32 %shfl_s, %shfl_b; add.s32 %qsum, %qsum, %shfl_s;

    @%p_l0 cvt.rn.f32.s32 %fsum, %qsum;
    @%p_l0 mul.f32 %s, %d, %fsum;
    @%p_l0 cvt.rn.f16.f32 %dh, %d;
    @%p_l0 cvt.rn.f16.f32 %sh, %s;
    @%p_l0 st.global.b16 [%ptr], %dh;
    @%p_l0 st.global.b16 [%ptr + 2], %sh;

    add.u32 %blk, %blk, 8;
    bra L_arnq_blk;
}

// ----------------------------------------------------------------------------
// 3. Fused SwiGLU In-Place + Q8_1 Block Quantization (`grid=n_blocks.div_ceil(4), block=128`)
//    4 warps = 4 blocks of 32 elements per CTA. Updates `gate` AND emits `q8_out`.
// ----------------------------------------------------------------------------
.visible .entry cipanion_swiglu_q8_1_f32(
    .param .u64 param_gate,
    .param .u64 param_up,
    .param .u64 param_q8_out,
    .param .u32 param_n_blocks
)
{
    .reg .pred %p_oob, %p_nz, %p_l0;
    .reg .u32 %r_tid, %warp, %lane, %blk, %n_blocks, %idx, %shfl_b, %f_b;
    .reg .s32 %qi, %qsum, %shfl_s;
    .reg .b16 %dh, %sh;
    .reg .u64 %gate, %up, %q8_base, %off64, %ptr;
    .reg .f32 %g, %u, %neg_g, %e, %denom, %silu, %val, %amax, %shfl_v, %d, %inv_d, %qf, %fsum, %s;

    ld.param.u64 %gate, [param_gate];
    ld.param.u64 %up, [param_up];
    ld.param.u64 %q8_base, [param_q8_out];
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
    cvt.u64.u32 %off64, %idx; shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %gate, %off64; ld.global.f32 %g, [%ptr];
    add.u64 %ptr, %up, %off64; ld.global.f32 %u, [%ptr];

    neg.f32 %neg_g, %g;
    mul.f32 %neg_g, %neg_g, 0f3fb8aa3b;
    ex2.approx.f32 %e, %neg_g;
    add.f32 %denom, 0f3f800000, %e;
    div.rn.f32 %silu, %g, %denom;
    mul.f32 %val, %silu, %u;

    add.u64 %ptr, %gate, %off64; st.global.f32 [%ptr], %val;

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

    cvt.u64.u32 %off64, %blk; mul.lo.u64 %off64, %off64, 36; add.u64 %ptr, %q8_base, %off64;
    cvt.u64.u32 %off64, %lane; add.u64 %off64, %ptr, %off64;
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

// ----------------------------------------------------------------------------
// 4. Parallel 2-Stage In-Graph GPU Argmax (`grid=128, block=256` -> `grid=1, block=128`)
//    Deterministic tie-breaking (lowest index wins), eliminates 600KB DtoH logits copy.
// ----------------------------------------------------------------------------
.visible .entry cipanion_argmax_f32_stage1(
    .param .u64 param_logits,
    .param .u64 param_part_val,
    .param .u64 param_part_idx,
    .param .u32 param_n
)
{
    .shared .align 4 .f32 smem_v[8];
    .shared .align 4 .u32 smem_i[8];
    .reg .pred %p_loop, %p_gt, %p_eq, %p_lt, %p_tie, %p_win, %p_l0, %p_t0, %p_wloop;
    .reg .u32 %r_ctaid, %r_tid, %warp, %lane, %n, %stride, %idx, %bidx, %pidx, %w;
    .reg .b32 %vb, %sb;
    .reg .u64 %logits, %pv_base, %pi_base, %sm_v, %sm_i, %tmp64, %ptr;
    .reg .f32 %val, %bval, %pval;

    ld.param.u64 %logits, [param_logits];
    ld.param.u64 %pv_base, [param_part_val];
    ld.param.u64 %pi_base, [param_part_idx];
    ld.param.u32 %n, [param_n];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u64 %sm_v, smem_v;
    mov.u64 %sm_i, smem_i;

    mov.f32 %bval, 0fff800000;
    mov.u32 %bidx, 0xffffffff;
    mov.u32 %stride, %nctaid.x;
    shl.b32 %stride, %stride, 8;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;

L_am1_loop:
    setp.lt.u32 %p_loop, %idx, %n;
    @!%p_loop bra L_am1_wred;
    cvt.u64.u32 %tmp64, %idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %logits, %tmp64;
    ld.global.f32 %val, [%ptr];
    setp.gt.f32 %p_gt, %val, %bval;
    setp.eq.f32 %p_eq, %val, %bval;
    setp.lt.u32 %p_lt, %idx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %val;
    @%p_win mov.u32 %bidx, %idx;
    add.u32 %idx, %idx, %stride;
    bra L_am1_loop;

L_am1_wred:
    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 16, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 16, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 8, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 8, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 4, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 4, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 2, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 2, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 1, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 1, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_v, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %bval;
    @%p_l0 add.u64 %ptr, %sm_i, %tmp64;
    @%p_l0 st.shared.u32 [%ptr], %bidx;

    bar.sync 0;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 ret;

    mov.f32 %bval, 0fff800000;
    mov.u32 %bidx, 0xffffffff;
    mov.u32 %w, 0;
L_am1_sred:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_am1_write;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_v, %tmp64; ld.shared.f32 %pval, [%ptr];
    add.u64 %ptr, %sm_i, %tmp64; ld.shared.u32 %pidx, [%ptr];
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;
    add.u32 %w, %w, 1;
    bra L_am1_sred;

L_am1_write:
    cvt.u64.u32 %tmp64, %r_ctaid; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %pv_base, %tmp64; st.global.f32 [%ptr], %bval;
    add.u64 %ptr, %pi_base, %tmp64; st.global.u32 [%ptr], %bidx;
    ret;
}

.visible .entry cipanion_argmax_f32_stage2(
    .param .u64 param_part_val,
    .param .u64 param_part_idx,
    .param .u64 param_out_tok,
    .param .u32 param_n_parts
)
{
    .shared .align 4 .f32 smem_v[4];
    .shared .align 4 .u32 smem_i[4];
    .reg .pred %p_in, %p_gt, %p_eq, %p_lt, %p_tie, %p_win, %p_l0, %p_t0, %p_wloop, %p_sentinel;
    .reg .u32 %r_tid, %warp, %lane, %n_parts, %bidx, %pidx, %w;
    .reg .b32 %vb, %sb;
    .reg .u64 %pv_base, %pi_base, %out_tok, %sm_v, %sm_i, %tmp64, %ptr;
    .reg .f32 %bval, %pval;

    ld.param.u64 %pv_base, [param_part_val];
    ld.param.u64 %pi_base, [param_part_idx];
    ld.param.u64 %out_tok, [param_out_tok];
    ld.param.u32 %n_parts, [param_n_parts];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u64 %sm_v, smem_v;
    mov.u64 %sm_i, smem_i;

    mov.f32 %bval, 0fff800000;
    mov.u32 %bidx, 0xffffffff;
    setp.lt.u32 %p_in, %r_tid, %n_parts;
    @%p_in cvt.u64.u32 %tmp64, %r_tid;
    @%p_in shl.b64 %tmp64, %tmp64, 2;
    @%p_in add.u64 %ptr, %pv_base, %tmp64; @%p_in ld.global.f32 %bval, [%ptr];
    @%p_in add.u64 %ptr, %pi_base, %tmp64; @%p_in ld.global.u32 %bidx, [%ptr];

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 16, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 16, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 8, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 8, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 4, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 4, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 2, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 2, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    mov.b32 %vb, %bval; shfl.sync.bfly.b32 %sb, %vb, 1, 31, 0xffffffff; mov.b32 %pval, %sb;
    shfl.sync.bfly.b32 %pidx, %bidx, 1, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;

    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp;
    @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_v, %tmp64;
    @%p_l0 st.shared.f32 [%ptr], %bval;
    @%p_l0 add.u64 %ptr, %sm_i, %tmp64;
    @%p_l0 st.shared.u32 [%ptr], %bidx;

    bar.sync 0;
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 ret;

    mov.f32 %bval, 0fff800000;
    mov.u32 %bidx, 0xffffffff;
    mov.u32 %w, 0;
L_am2_sred:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_am2_write;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_v, %tmp64; ld.shared.f32 %pval, [%ptr];
    add.u64 %ptr, %sm_i, %tmp64; ld.shared.u32 %pidx, [%ptr];
    setp.gt.f32 %p_gt, %pval, %bval; setp.eq.f32 %p_eq, %pval, %bval; setp.lt.u32 %p_lt, %pidx, %bidx;
    and.pred %p_tie, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_tie;
    @%p_win mov.f32 %bval, %pval; @%p_win mov.u32 %bidx, %pidx;
    add.u32 %w, %w, 1;
    bra L_am2_sred;

L_am2_write:
    setp.eq.u32 %p_sentinel, %bidx, 0xffffffff;
    @%p_sentinel mov.u32 %bidx, 0;
    st.global.u32 [%out_tok], %bidx;
    ret;
}

// ----------------------------------------------------------------------------
// 5. GPU-Resident Q4_0 / TurboQuant (H_32 rotated 4-bit) KV Append Kernels
//    Each 32-elem block stores 16 packed nibble bytes (even=lo, odd=hi, +8 bias) + 2B f16 scale.
// ----------------------------------------------------------------------------
.visible .entry cipanion_kv_append_q4_dpos(
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u32 param_kv_dim,
    .param .u64 param_d_pos,
    .param .u32 param_apply_wht
)
{
    .reg .pred %p_oob, %p_wht, %p_p0, %p_nz, %p_even, %p_l0;
    .reg .u32 %blk_idx, %lane, %kv_dim, %n_blks_pos, %dst_pos, %in_elem, %dst_blk, %apply_wht, %bit;
    .reg .u32 %qku, %qvu, %peer_k, %peer_v, %pk, %pv, %ab_b, %shfl_b;
    .reg .s32 %qki, %qvi;
    .reg .b16 %sh;
    .reg .u64 %kq, %ks, %vq, %vs, %ki, %vi, %d_pos_ptr, %off64, %ptr;
    .reg .f32 %kf, %vf, %peer_f, %sum_f, %diff_f, %ak, %av, %shfl_v, %sk, %sv, %inv_sk, %inv_sv, %qf;

    ld.param.u64 %kq, [param_k_q];
    ld.param.u64 %ks, [param_k_s];
    ld.param.u64 %vq, [param_v_q];
    ld.param.u64 %vs, [param_v_s];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u64 %d_pos_ptr, [param_d_pos];
    ld.param.u32 %apply_wht, [param_apply_wht];

    shr.u32 %n_blks_pos, %kv_dim, 5;
    mov.u32 %blk_idx, %ctaid.x;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %blk_idx, %n_blks_pos;
    @%p_oob ret;

    ld.global.u32 %dst_pos, [%d_pos_ptr];

    shl.b32 %in_elem, %blk_idx, 5;
    add.u32 %in_elem, %in_elem, %lane;
    cvt.u64.u32 %off64, %in_elem; shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ki, %off64; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %off64; ld.global.f32 %vf, [%ptr];

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_kaq4d_quant;

    // 5-stage H_32 Walsh-Hadamard transform for K & V
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mul.f32 %kf, %kf, 0f3e3504f3;

    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mul.f32 %vf, %vf, 0f3e3504f3;

L_kaq4d_quant:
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

    div.approx.f32 %sk, %ak, 0f40e00000;
    setp.gt.f32 %p_nz, %ak, 0f00000000;
    mov.f32 %inv_sk, 0f00000000;
    @%p_nz div.approx.f32 %inv_sk, 0f40e00000, %ak;

    div.approx.f32 %sv, %av, 0f40e00000;
    setp.gt.f32 %p_nz, %av, 0f00000000;
    mov.f32 %inv_sv, 0f00000000;
    @%p_nz div.approx.f32 %inv_sv, 0f40e00000, %av;

    mul.f32 %qf, %kf, %inv_sk; cvt.rni.s32.f32 %qki, %qf; min.s32 %qki, %qki, 7; max.s32 %qki, %qki, -7;
    mul.f32 %qf, %vf, %inv_sv; cvt.rni.s32.f32 %qvi, %qf; min.s32 %qvi, %qvi, 7; max.s32 %qvi, %qvi, -7;

    add.s32 %qki, %qki, 8; mov.b32 %qku, %qki;
    add.s32 %qvi, %qvi, 8; mov.b32 %qvu, %qvi;

    shfl.sync.down.b32 %peer_k, %qku, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %peer_v, %qvu, 1, 31, 0xffffffff;

    mad.lo.u32 %dst_blk, %dst_pos, %n_blks_pos, %blk_idx;
    and.b32 %bit, %lane, 1;
    setp.eq.u32 %p_even, %bit, 0;
    @%p_even shl.b32 %peer_k, %peer_k, 4;
    @%p_even or.b32 %pk, %qku, %peer_k;
    @%p_even shl.b32 %peer_v, %peer_v, 4;
    @%p_even or.b32 %pv, %qvu, %peer_v;
    @%p_even cvt.u64.u32 %off64, %dst_blk;
    @%p_even shl.b64 %off64, %off64, 4;
    @%p_even shr.u32 %bit, %lane, 1;
    @%p_even cvt.u64.u32 %ptr, %bit;
    @%p_even add.u64 %off64, %off64, %ptr;
    @%p_even add.u64 %ptr, %kq, %off64; @%p_even st.global.u8 [%ptr], %pk;
    @%p_even add.u64 %ptr, %vq, %off64; @%p_even st.global.u8 [%ptr], %pv;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.u64.u32 %off64, %dst_blk; shl.b64 %off64, %off64, 1;
    cvt.rn.f16.f32 %sh, %sk; add.u64 %ptr, %ks, %off64; st.global.b16 [%ptr], %sh;
    cvt.rn.f16.f32 %sh, %sv; add.u64 %ptr, %vs, %off64; st.global.b16 [%ptr], %sh;
    ret;
}

.visible .entry cipanion_kv_append_q4_batch(
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u32 param_kv_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .u32 param_apply_wht
)
{
    .reg .pred %p_oob, %p_wht, %p_p0, %p_nz, %p_even, %p_l0;
    .reg .u32 %blk_idx, %lane, %kv_dim, %start_pos, %batch_size, %n_blks_pos, %total_blks, %b, %blk_in_pos, %dst_pos, %in_elem, %dst_blk, %apply_wht, %bit;
    .reg .u32 %qku, %qvu, %peer_k, %peer_v, %pk, %pv, %ab_b, %shfl_b;
    .reg .s32 %qki, %qvi;
    .reg .b16 %sh;
    .reg .u64 %kq, %ks, %vq, %vs, %ki, %vi, %off64, %ptr;
    .reg .f32 %kf, %vf, %peer_f, %sum_f, %diff_f, %ak, %av, %shfl_v, %sk, %sv, %inv_sk, %inv_sv, %qf;

    ld.param.u64 %kq, [param_k_q];
    ld.param.u64 %ks, [param_k_s];
    ld.param.u64 %vq, [param_v_q];
    ld.param.u64 %vs, [param_v_s];
    ld.param.u64 %ki, [param_k_in];
    ld.param.u64 %vi, [param_v_in];
    ld.param.u32 %kv_dim, [param_kv_dim];
    ld.param.u32 %start_pos, [param_start_pos];
    ld.param.u32 %batch_size, [param_batch_size];
    ld.param.u32 %apply_wht, [param_apply_wht];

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
    cvt.u64.u32 %off64, %in_elem; shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ki, %off64; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %off64; ld.global.f32 %vf, [%ptr];

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_kaq4b_quant;

    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mul.f32 %kf, %kf, 0f3e3504f3;

    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mul.f32 %vf, %vf, 0f3e3504f3;

L_kaq4b_quant:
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

    div.approx.f32 %sk, %ak, 0f40e00000;
    setp.gt.f32 %p_nz, %ak, 0f00000000;
    mov.f32 %inv_sk, 0f00000000;
    @%p_nz div.approx.f32 %inv_sk, 0f40e00000, %ak;

    div.approx.f32 %sv, %av, 0f40e00000;
    setp.gt.f32 %p_nz, %av, 0f00000000;
    mov.f32 %inv_sv, 0f00000000;
    @%p_nz div.approx.f32 %inv_sv, 0f40e00000, %av;

    mul.f32 %qf, %kf, %inv_sk; cvt.rni.s32.f32 %qki, %qf; min.s32 %qki, %qki, 7; max.s32 %qki, %qki, -7;
    mul.f32 %qf, %vf, %inv_sv; cvt.rni.s32.f32 %qvi, %qf; min.s32 %qvi, %qvi, 7; max.s32 %qvi, %qvi, -7;

    add.s32 %qki, %qki, 8; mov.b32 %qku, %qki;
    add.s32 %qvi, %qvi, 8; mov.b32 %qvu, %qvi;

    shfl.sync.down.b32 %peer_k, %qku, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %peer_v, %qvu, 1, 31, 0xffffffff;

    mad.lo.u32 %dst_blk, %dst_pos, %n_blks_pos, %blk_in_pos;
    and.b32 %bit, %lane, 1;
    setp.eq.u32 %p_even, %bit, 0;
    @%p_even shl.b32 %peer_k, %peer_k, 4;
    @%p_even or.b32 %pk, %qku, %peer_k;
    @%p_even shl.b32 %peer_v, %peer_v, 4;
    @%p_even or.b32 %pv, %qvu, %peer_v;
    @%p_even cvt.u64.u32 %off64, %dst_blk;
    @%p_even shl.b64 %off64, %off64, 4;
    @%p_even shr.u32 %bit, %lane, 1;
    @%p_even cvt.u64.u32 %ptr, %bit;
    @%p_even add.u64 %off64, %off64, %ptr;
    @%p_even add.u64 %ptr, %kq, %off64; @%p_even st.global.u8 [%ptr], %pk;
    @%p_even add.u64 %ptr, %vq, %off64; @%p_even st.global.u8 [%ptr], %pv;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.u64.u32 %off64, %dst_blk; shl.b64 %off64, %off64, 1;
    cvt.rn.f16.f32 %sh, %sk; add.u64 %ptr, %ks, %off64; st.global.b16 [%ptr], %sh;
    cvt.rn.f16.f32 %sh, %sv; add.u64 %ptr, %vs, %off64; st.global.b16 [%ptr], %sh;
    ret;
}

.visible .entry cipanion_kv_append_q4_paged(
    .param .u64 param_k_q,
    .param .u64 param_k_s,
    .param .u64 param_v_q,
    .param .u64 param_v_s,
    .param .u64 param_k_in,
    .param .u64 param_v_in,
    .param .u64 param_block_table,
    .param .u32 param_kv_dim,
    .param .u32 param_start_pos,
    .param .u32 param_batch_size,
    .param .u32 param_apply_wht
)
{
    .reg .pred %p_oob, %p_wht, %p_p0, %p_nz, %p_even, %p_l0;
    .reg .u32 %blk_idx, %lane, %kv_dim, %start_pos, %batch_size, %n_blks_pos, %total_blks, %b, %blk_in_pos, %log_pos, %l_blk, %b_off, %p_blk, %dst_pos, %in_elem, %dst_blk, %apply_wht, %bit;
    .reg .u32 %qku, %qvu, %peer_k, %peer_v, %pk, %pv, %ab_b, %shfl_b;
    .reg .s32 %qki, %qvi;
    .reg .b16 %sh;
    .reg .u64 %kq, %ks, %vq, %vs, %ki, %vi, %bt, %bt_off, %off64, %ptr;
    .reg .f32 %kf, %vf, %peer_f, %sum_f, %diff_f, %ak, %av, %shfl_v, %sk, %sv, %inv_sk, %inv_sv, %qf;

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
    ld.param.u32 %apply_wht, [param_apply_wht];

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
    cvt.u64.u32 %bt_off, %l_blk; shl.b64 %bt_off, %bt_off, 2;
    add.u64 %ptr, %bt, %bt_off;
    ld.global.u32 %p_blk, [%ptr];
    shl.b32 %dst_pos, %p_blk, 4;
    or.b32 %dst_pos, %dst_pos, %b_off;

    shl.b32 %in_elem, %blk_idx, 5;
    add.u32 %in_elem, %in_elem, %lane;
    cvt.u64.u32 %off64, %in_elem; shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ki, %off64; ld.global.f32 %kf, [%ptr];
    add.u64 %ptr, %vi, %off64; ld.global.f32 %vf, [%ptr];

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_kaq4p_quant;

    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %kf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %kf, %peer_f; sub.f32 %diff_f, %peer_f, %kf; and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %kf, %sum_f, %diff_f, %p_p0;
    mul.f32 %kf, %kf, 0f3e3504f3;

    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mov.b32 %ab_b, %vf; shfl.sync.bfly.b32 %shfl_b, %ab_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b;
    add.f32 %sum_f, %vf, %peer_f; sub.f32 %diff_f, %peer_f, %vf; and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0; selp.f32 %vf, %sum_f, %diff_f, %p_p0;
    mul.f32 %vf, %vf, 0f3e3504f3;

L_kaq4p_quant:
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

    div.approx.f32 %sk, %ak, 0f40e00000;
    setp.gt.f32 %p_nz, %ak, 0f00000000;
    mov.f32 %inv_sk, 0f00000000;
    @%p_nz div.approx.f32 %inv_sk, 0f40e00000, %ak;

    div.approx.f32 %sv, %av, 0f40e00000;
    setp.gt.f32 %p_nz, %av, 0f00000000;
    mov.f32 %inv_sv, 0f00000000;
    @%p_nz div.approx.f32 %inv_sv, 0f40e00000, %av;

    mul.f32 %qf, %kf, %inv_sk; cvt.rni.s32.f32 %qki, %qf; min.s32 %qki, %qki, 7; max.s32 %qki, %qki, -7;
    mul.f32 %qf, %vf, %inv_sv; cvt.rni.s32.f32 %qvi, %qf; min.s32 %qvi, %qvi, 7; max.s32 %qvi, %qvi, -7;

    add.s32 %qki, %qki, 8; mov.b32 %qku, %qki;
    add.s32 %qvi, %qvi, 8; mov.b32 %qvu, %qvi;

    shfl.sync.down.b32 %peer_k, %qku, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %peer_v, %qvu, 1, 31, 0xffffffff;

    mad.lo.u32 %dst_blk, %dst_pos, %n_blks_pos, %blk_in_pos;
    and.b32 %bit, %lane, 1;
    setp.eq.u32 %p_even, %bit, 0;
    @%p_even shl.b32 %peer_k, %peer_k, 4;
    @%p_even or.b32 %pk, %qku, %peer_k;
    @%p_even shl.b32 %peer_v, %peer_v, 4;
    @%p_even or.b32 %pv, %qvu, %peer_v;
    @%p_even cvt.u64.u32 %off64, %dst_blk;
    @%p_even shl.b64 %off64, %off64, 4;
    @%p_even shr.u32 %bit, %lane, 1;
    @%p_even cvt.u64.u32 %ptr, %bit;
    @%p_even add.u64 %off64, %off64, %ptr;
    @%p_even add.u64 %ptr, %kq, %off64; @%p_even st.global.u8 [%ptr], %pk;
    @%p_even add.u64 %ptr, %vq, %off64; @%p_even st.global.u8 [%ptr], %pv;

    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 ret;
    cvt.u64.u32 %off64, %dst_blk; shl.b64 %off64, %off64, 1;
    cvt.rn.f16.f32 %sh, %sk; add.u64 %ptr, %ks, %off64; st.global.b16 [%ptr], %sh;
    cvt.rn.f16.f32 %sh, %sv; add.u64 %ptr, %vs, %off64; st.global.b16 [%ptr], %sh;
    ret;
}

// ----------------------------------------------------------------------------
// 6. FlashDecoding Split-4 Q4_0 / TurboQuant Decode Attention Stage 1:
//    `grid=(n_heads, 4, 1), block=128`, writes partial `(O, m, l)` matching `decode_reduce`.
// ----------------------------------------------------------------------------
.visible .entry cipanion_flash_attn_q4_decode_split_dpos(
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
    .param .f32 param_scale,
    .param .u32 param_apply_wht
)
{
    .shared .align 4 .f32 smem_m[4];
    .shared .align 4 .f32 smem_l[4];
    .shared .align 16 .f32 smem_o[512];

    .reg .pred %p_oob, %p_c, %p_wht, %p_p0, %p_t, %p_l0, %p_w0, %p_w0l0, %p_wloop, %p_wpos;
    .reg .u32 %h, %split, %r_tid, %warp, %lane, %c4, %n_heads, %n_kv_heads, %hd, %pos, %attend_len, %apply_wht, %bit;
    .reg .u32 %kv_group, %kv_h, %pos_stride, %kv_base_h, %t, %kv_off, %blk_off, %pk2, %u, %w, %t_u32, %slot;
    .reg .s32 %qi;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %part_base, %d_pos_ptr;
    .reg .u64 %sm_m, %sm_l, %sm_o, %tmp64, %ptr, %m_off, %l_off;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3;
    .reg .f32 %t0, %t1, %t2, %t3, %peer_f, %sum_f, %diff_f, %dloc;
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
    ld.param.u32 %apply_wht, [param_apply_wht];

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

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_faq4s_init_accum;

    // 5-stage H_32 on 4-elem-per-lane Q vector (`bits 0,1` in-register, `bits 2,3,4` via lane^1,2,4)
    add.f32 %t0, %q0, %q1; sub.f32 %t1, %q0, %q1; add.f32 %t2, %q2, %q3; sub.f32 %t3, %q2, %q3;
    add.f32 %q0, %t0, %t2; add.f32 %q1, %t1, %t3; sub.f32 %q2, %t0, %t2; sub.f32 %q3, %t1, %t3;

    and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    mul.f32 %q0, %q0, 0f3e3504f3;
    mul.f32 %q1, %q1, 0f3e3504f3;
    mul.f32 %q2, %q2, 0f3e3504f3;
    mul.f32 %q3, %q3, 0f3e3504f3;

L_faq4s_init_accum:
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    shl.b32 %t, %split, 2;
    add.u32 %t, %t, %warp;

L_faq4s_t:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_faq4s_merge;

    mov.f32 %dot, 0f00000000;
    @%p_c mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    @%p_c add.u32 %kv_off, %kv_off, %c4;
    @%p_c shr.u32 %t_u32, %kv_off, 1;
    @%p_c cvt.u64.u32 %tmp64, %t_u32;
    @%p_c add.u64 %ptr, %kq_base, %tmp64;
    @%p_c ld.global.u16 %pk2, [%ptr];
    @%p_c shr.u32 %blk_off, %kv_off, 5;
    @%p_c cvt.u64.u32 %tmp64, %blk_off; shl.b64 %tmp64, %tmp64, 1;
    @%p_c add.u64 %ptr, %ks_base, %tmp64;
    @%p_c ld.global.b16 %sh, [%ptr];
    @%p_c cvt.f32.f16 %sc, %sh;

    @%p_c and.b32 %u, %pk2, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k0, %qi; @%p_c mul.f32 %dloc, %q0, %k0;
    @%p_c shr.u32 %u, %pk2, 4; @%p_c and.b32 %u, %u, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k1, %qi; @%p_c fma.rn.f32 %dloc, %q1, %k1, %dloc;
    @%p_c shr.u32 %u, %pk2, 8; @%p_c and.b32 %u, %u, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k2, %qi; @%p_c fma.rn.f32 %dloc, %q2, %k2, %dloc;
    @%p_c shr.u32 %u, %pk2, 12; @%p_c and.b32 %u, %u, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k3, %qi; @%p_c fma.rn.f32 %dloc, %q3, %k3, %dloc;
    @%p_c mul.f32 %dot, %dloc, %sc;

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

    @%p_c cvt.u64.u32 %tmp64, %t_u32; add.u64 %ptr, %vq_base, %tmp64; ld.global.u16 %pk2, [%ptr];
    @%p_c cvt.u64.u32 %tmp64, %blk_off; shl.b64 %tmp64, %tmp64, 1; add.u64 %ptr, %vs_base, %tmp64; ld.global.b16 %sh, [%ptr];
    @%p_c cvt.f32.f16 %sc, %sh;
    @%p_c mul.f32 %p_sc, %p_val, %sc;
    @%p_c and.b32 %u, %pk2, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k0, %qi; @%p_c mul.f32 %o0, %o0, %alpha; @%p_c fma.rn.f32 %o0, %p_sc, %k0, %o0;
    @%p_c shr.u32 %u, %pk2, 4; @%p_c and.b32 %u, %u, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k1, %qi; @%p_c mul.f32 %o1, %o1, %alpha; @%p_c fma.rn.f32 %o1, %p_sc, %k1, %o1;
    @%p_c shr.u32 %u, %pk2, 8; @%p_c and.b32 %u, %u, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k2, %qi; @%p_c mul.f32 %o2, %o2, %alpha; @%p_c fma.rn.f32 %o2, %p_sc, %k2, %o2;
    @%p_c shr.u32 %u, %pk2, 12; @%p_c and.b32 %u, %u, 15; @%p_c mov.b32 %qi, %u; @%p_c sub.s32 %qi, %qi, 8; @%p_c cvt.rn.f32.s32 %k3, %qi; @%p_c mul.f32 %o3, %o3, %alpha; @%p_c fma.rn.f32 %o3, %p_sc, %k3, %o3;

    add.u32 %t, %t, 16;
    bra L_faq4s_t;

L_faq4s_merge:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp; shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_m, %tmp64; @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sm_l, %tmp64; @%p_l0 st.shared.f32 [%ptr], %l_i;

    @%p_c shl.b32 %t_u32, %warp, 7; @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32; @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %sm_o, %tmp64;
    @%p_c st.shared.v4.f32 [%ptr], {%o0, %o1, %o2, %o3};

    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_faq4s_mmax:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faq4s_comb;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_m, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_faq4s_mmax;

L_faq4s_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %w, 0;
L_faq4s_cloop:
    setp.lt.u32 %p_wloop, %w, 4;
    @!%p_wloop bra L_faq4s_store;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sm_l, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_faq4s_cnext;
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
L_faq4s_cnext:
    add.u32 %w, %w, 1;
    bra L_faq4s_cloop;

L_faq4s_store:
    shl.b32 %slot, %h, 2; add.u32 %slot, %slot, %split;
    @%p_c shl.b32 %t_u32, %slot, 7; @%p_c add.u32 %t_u32, %t_u32, %c4;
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

// FlashDecoding Split-4 Stage 2 Reduce with optional single final `H_32` V-unrotation (`TurboQuant`).
.visible .entry cipanion_flash_attn_decode_reduce_wht(
    .param .u64 param_part,
    .param .u64 param_out,
    .param .u32 param_n_heads,
    .param .u32 param_head_dim,
    .param .u32 param_apply_wht
)
{
    .reg .pred %p_oob, %p_c, %p_sloop, %p_spos, %p_lpos, %p_wht, %p_p0;
    .reg .u32 %h, %lane, %c4, %n_heads, %hd, %apply_wht, %s, %slot, %t_u32, %bit;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %part_base, %out_base, %m_off, %l_off, %tmp64, %ptr;
    .reg .f32 %m_max, %l_tot, %ms, %ls, %diff, %sw, %inv_l;
    .reg .f32 %k0, %k1, %k2, %k3, %ot0, %ot1, %ot2, %ot3, %t0, %t1, %t2, %t3, %peer_f, %sum_f, %diff_f;

    ld.param.u64 %part_base, [param_part];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %apply_wht, [param_apply_wht];

    mov.u32 %h, %ctaid.x;
    setp.ge.u32 %p_oob, %h, %n_heads;
    @%p_oob ret;

    mov.u32 %lane, %tid.x;
    shl.b32 %c4, %lane, 2;
    setp.lt.u32 %p_c, %c4, %hd;

    cvt.u64.u32 %m_off, %n_heads; shl.b64 %m_off, %m_off, 11;
    cvt.u64.u32 %l_off, %n_heads; shl.b64 %l_off, %l_off, 4; add.u64 %l_off, %m_off, %l_off;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %s, 0;
L_farw_mmax:
    setp.lt.u32 %p_sloop, %s, 4;
    @!%p_sloop bra L_farw_comb;
    shl.b32 %slot, %h, 2; add.u32 %slot, %slot, %s;
    cvt.u64.u32 %tmp64, %slot; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %l_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ls, [%ptr];
    setp.gt.f32 %p_spos, %ls, 0f00000000;
    add.u64 %ptr, %part_base, %m_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ms, [%ptr];
    @%p_spos max.f32 %m_max, %m_max, %ms;
    add.u32 %s, %s, 1;
    bra L_farw_mmax;

L_farw_comb:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %ot0, 0f00000000; mov.f32 %ot1, 0f00000000; mov.f32 %ot2, 0f00000000; mov.f32 %ot3, 0f00000000;
    mov.u32 %s, 0;
L_farw_cloop:
    setp.lt.u32 %p_sloop, %s, 4;
    @!%p_sloop bra L_farw_fin;
    shl.b32 %slot, %h, 2; add.u32 %slot, %slot, %s;
    cvt.u64.u32 %tmp64, %slot; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %part_base, %l_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ls, [%ptr];
    setp.gt.f32 %p_spos, %ls, 0f00000000;
    @!%p_spos bra L_farw_cnext;
    add.u64 %ptr, %part_base, %m_off; add.u64 %ptr, %ptr, %tmp64; ld.global.f32 %ms, [%ptr];
    sub.f32 %diff, %ms, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %ls, %sw, %l_tot;
    @%p_c shl.b32 %t_u32, %slot, 7; @%p_c add.u32 %t_u32, %t_u32, %c4;
    @%p_c cvt.u64.u32 %tmp64, %t_u32; @%p_c shl.b64 %tmp64, %tmp64, 2;
    @%p_c add.u64 %ptr, %part_base, %tmp64;
    @%p_c ld.global.v4.f32 {%k0, %k1, %k2, %k3}, [%ptr];
    @%p_c fma.rn.f32 %ot0, %k0, %sw, %ot0;
    @%p_c fma.rn.f32 %ot1, %k1, %sw, %ot1;
    @%p_c fma.rn.f32 %ot2, %k2, %sw, %ot2;
    @%p_c fma.rn.f32 %ot3, %k3, %sw, %ot3;
L_farw_cnext:
    add.u32 %s, %s, 1;
    bra L_farw_cloop;

L_farw_fin:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.approx.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %ot0, %ot0, %inv_l;
    mul.f32 %ot1, %ot1, %inv_l;
    mul.f32 %ot2, %ot2, %inv_l;
    mul.f32 %ot3, %ot3, %inv_l;

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_farw_store;

    // 5-stage H_32 unrotation across all 32 lanes (convergent mask 0xffffffff)
    add.f32 %t0, %ot0, %ot1; sub.f32 %t1, %ot0, %ot1; add.f32 %t2, %ot2, %ot3; sub.f32 %t3, %ot2, %ot3;
    add.f32 %ot0, %t0, %t2; add.f32 %ot1, %t1, %t3; sub.f32 %ot2, %t0, %t2; sub.f32 %ot3, %t1, %t3;

    and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %ot0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot0, %peer_f; sub.f32 %diff_f, %peer_f, %ot0; selp.f32 %ot0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot1, %peer_f; sub.f32 %diff_f, %peer_f, %ot1; selp.f32 %ot1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot2, %peer_f; sub.f32 %diff_f, %peer_f, %ot2; selp.f32 %ot2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot3, %peer_f; sub.f32 %diff_f, %peer_f, %ot3; selp.f32 %ot3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %ot0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot0, %peer_f; sub.f32 %diff_f, %peer_f, %ot0; selp.f32 %ot0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot1, %peer_f; sub.f32 %diff_f, %peer_f, %ot1; selp.f32 %ot1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot2, %peer_f; sub.f32 %diff_f, %peer_f, %ot2; selp.f32 %ot2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot3, %peer_f; sub.f32 %diff_f, %peer_f, %ot3; selp.f32 %ot3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %ot0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot0, %peer_f; sub.f32 %diff_f, %peer_f, %ot0; selp.f32 %ot0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot1, %peer_f; sub.f32 %diff_f, %peer_f, %ot1; selp.f32 %ot1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot2, %peer_f; sub.f32 %diff_f, %peer_f, %ot2; selp.f32 %ot2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %ot3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %ot3, %peer_f; sub.f32 %diff_f, %peer_f, %ot3; selp.f32 %ot3, %sum_f, %diff_f, %p_p0;

    mul.f32 %ot0, %ot0, 0f3e3504f3;
    mul.f32 %ot1, %ot1, 0f3e3504f3;
    mul.f32 %ot2, %ot2, 0f3e3504f3;
    mul.f32 %ot3, %ot3, 0f3e3504f3;

L_farw_store:
    @!%p_c ret;
    mul.lo.u32 %t_u32, %h, %hd; add.u32 %t_u32, %t_u32, %c4;
    cvt.u64.u32 %tmp64, %t_u32; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.v4.f32 [%ptr], {%ot0, %ot1, %ot2, %ot3};
    ret;
}

// ----------------------------------------------------------------------------
// 7. Batched & Paged Q4_0 / TurboQuant FlashAttention Kernels (head_dim <= 128, % 32 == 0)
//    `grid=(n_heads, batch_size, 1), block=256` (8 warps, Split-T online softmax).
// ----------------------------------------------------------------------------
.visible .entry cipanion_flash_attn_q4_batch(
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
    .param .f32 param_scale,
    .param .u32 param_apply_wht
)
{
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_l[8];
    .shared .align 4 .f32 smem_o[2048];

    .reg .pred %p_oob, %p_t, %p_wht, %p_p0, %p_l0, %p_lpos, %p_wloop, %p_wpos;
    .reg .pred %p_d0, %p_d1, %p_d2, %p_d3;
    .reg .u32 %h, %b, %r_tid, %warp, %lane, %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %attend_len, %apply_wht, %bit;
    .reg .u32 %kv_group, %kv_h, %t, %pos_stride, %kv_base_h, %kv_off, %kv_blk_off, %qh_idx, %d, %w, %wo_idx, %nib_shift, %u;
    .reg .s32 %qi;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %out_base, %sm_base, %sl_base, %so_base;
    .reg .u64 %tmp64, %h_off, %kv_q_off, %kv_s_off, %kq_ptr, %ks_ptr, %vq_ptr, %vs_ptr, %ptr, %lane_half, %lane_fbytes;
    .reg .f32 %scale, %sc, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score, %peer_f, %sum_f, %diff_f;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3;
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
    ld.param.u32 %apply_wht, [param_apply_wht];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads; @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch_size; @%p_oob ret;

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
    cvt.u64.u32 %tmp64, %qh_idx; cvt.u64.u32 %h_off, %hd; mul.lo.u64 %h_off, %tmp64, %h_off; shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    cvt.u64.u32 %tmp64, %lane; shl.b64 %lane_fbytes, %tmp64, 2;
    add.u64 %ptr, %q_base, %lane_fbytes;

    shr.u32 %bit, %lane, 1; cvt.u64.u32 %lane_half, %bit;
    and.b32 %nib_shift, %lane, 1; shl.b32 %nib_shift, %nib_shift, 2;

    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32; setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64; setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96; setp.lt.u32 %p_d3, %d, %hd;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p_d0 ld.global.f32 %q0, [%ptr];
    @%p_d1 ld.global.f32 %q1, [%ptr + 128];
    @%p_d2 ld.global.f32 %q2, [%ptr + 256];
    @%p_d3 ld.global.f32 %q3, [%ptr + 384];

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_fabq4_init;

    // H_32 transform per 32-elem block across warp lanes (1 elem/lane in q0..q3)
    and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    mul.f32 %q0, %q0, 0f3e3504f3;
    mul.f32 %q1, %q1, 0f3e3504f3;
    mul.f32 %q2, %q2, 0f3e3504f3;
    mul.f32 %q3, %q3, 0f3e3504f3;

L_fabq4_init:
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_fabq4_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fabq4_merge_store;

    mad.lo.u32 %kv_off, %t, %pos_stride, %kv_base_h;
    cvt.u64.u32 %kv_q_off, %kv_off; shr.b64 %kv_q_off, %kv_q_off, 1;
    shr.u32 %kv_blk_off, %kv_off, 5;
    cvt.u64.u32 %kv_s_off, %kv_blk_off; shl.b64 %kv_s_off, %kv_s_off, 1;

    add.u64 %kq_ptr, %kq_base, %kv_q_off; add.u64 %kq_ptr, %kq_ptr, %lane_half;
    add.u64 %ks_ptr, %ks_base, %kv_s_off;

    mov.f32 %dot, 0f00000000;
    @%p_d0 ld.global.b16 %sh, [%ks_ptr];     @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.u8 %u, [%kq_ptr];      @%p_d0 shr.u32 %u, %u, %nib_shift; @%p_d0 and.b32 %u, %u, 15; @%p_d0 mov.b32 %qi, %u; @%p_d0 sub.s32 %qi, %qi, 8; @%p_d0 cvt.rn.f32.s32 %kv, %qi; @%p_d0 mul.f32 %kv, %kv, %sc; @%p_d0 fma.rn.f32 %dot, %q0, %kv, %dot;
    @%p_d1 ld.global.b16 %sh, [%ks_ptr + 2]; @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.u8 %u, [%kq_ptr + 16]; @%p_d1 shr.u32 %u, %u, %nib_shift; @%p_d1 and.b32 %u, %u, 15; @%p_d1 mov.b32 %qi, %u; @%p_d1 sub.s32 %qi, %qi, 8; @%p_d1 cvt.rn.f32.s32 %kv, %qi; @%p_d1 mul.f32 %kv, %kv, %sc; @%p_d1 fma.rn.f32 %dot, %q1, %kv, %dot;
    @%p_d2 ld.global.b16 %sh, [%ks_ptr + 4]; @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.u8 %u, [%kq_ptr + 32]; @%p_d2 shr.u32 %u, %u, %nib_shift; @%p_d2 and.b32 %u, %u, 15; @%p_d2 mov.b32 %qi, %u; @%p_d2 sub.s32 %qi, %qi, 8; @%p_d2 cvt.rn.f32.s32 %kv, %qi; @%p_d2 mul.f32 %kv, %kv, %sc; @%p_d2 fma.rn.f32 %dot, %q2, %kv, %dot;
    @%p_d3 ld.global.b16 %sh, [%ks_ptr + 6]; @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.u8 %u, [%kq_ptr + 48]; @%p_d3 shr.u32 %u, %u, %nib_shift; @%p_d3 and.b32 %u, %u, 15; @%p_d3 mov.b32 %qi, %u; @%p_d3 sub.s32 %qi, %qi, 8; @%p_d3 cvt.rn.f32.s32 %kv, %qi; @%p_d3 mul.f32 %kv, %kv, %sc; @%p_d3 fma.rn.f32 %dot, %q3, %kv, %dot;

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

    add.u64 %vq_ptr, %vq_base, %kv_q_off; add.u64 %vq_ptr, %vq_ptr, %lane_half;
    add.u64 %vs_ptr, %vs_base, %kv_s_off;

    @%p_d0 mul.f32 %o0, %o0, %alpha; @%p_d0 ld.global.b16 %sh, [%vs_ptr];     @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.u8 %u, [%vq_ptr];      @%p_d0 shr.u32 %u, %u, %nib_shift; @%p_d0 and.b32 %u, %u, 15; @%p_d0 mov.b32 %qi, %u; @%p_d0 sub.s32 %qi, %qi, 8; @%p_d0 cvt.rn.f32.s32 %vv, %qi; @%p_d0 mul.f32 %vv, %vv, %sc; @%p_d0 fma.rn.f32 %o0, %p_val, %vv, %o0;
    @%p_d1 mul.f32 %o1, %o1, %alpha; @%p_d1 ld.global.b16 %sh, [%vs_ptr + 2]; @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.u8 %u, [%vq_ptr + 16]; @%p_d1 shr.u32 %u, %u, %nib_shift; @%p_d1 and.b32 %u, %u, 15; @%p_d1 mov.b32 %qi, %u; @%p_d1 sub.s32 %qi, %qi, 8; @%p_d1 cvt.rn.f32.s32 %vv, %qi; @%p_d1 mul.f32 %vv, %vv, %sc; @%p_d1 fma.rn.f32 %o1, %p_val, %vv, %o1;
    @%p_d2 mul.f32 %o2, %o2, %alpha; @%p_d2 ld.global.b16 %sh, [%vs_ptr + 4]; @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.u8 %u, [%vq_ptr + 32]; @%p_d2 shr.u32 %u, %u, %nib_shift; @%p_d2 and.b32 %u, %u, 15; @%p_d2 mov.b32 %qi, %u; @%p_d2 sub.s32 %qi, %qi, 8; @%p_d2 cvt.rn.f32.s32 %vv, %qi; @%p_d2 mul.f32 %vv, %vv, %sc; @%p_d2 fma.rn.f32 %o2, %p_val, %vv, %o2;
    @%p_d3 mul.f32 %o3, %o3, %alpha; @%p_d3 ld.global.b16 %sh, [%vs_ptr + 6]; @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.u8 %u, [%vq_ptr + 48]; @%p_d3 shr.u32 %u, %u, %nib_shift; @%p_d3 and.b32 %u, %u, 15; @%p_d3 mov.b32 %qi, %u; @%p_d3 sub.s32 %qi, %qi, 8; @%p_d3 cvt.rn.f32.s32 %vv, %qi; @%p_d3 mul.f32 %vv, %vv, %sc; @%p_d3 fma.rn.f32 %o3, %p_val, %vv, %o3;

    add.u32 %t, %t, 8;
    bra L_fabq4_t_loop;

L_fabq4_merge_store:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp; @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_base, %tmp64; @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sl_base, %tmp64; @%p_l0 st.shared.f32 [%ptr], %l_i;

    shl.b32 %wo_idx, %warp, 8; add.u32 %wo_idx, %wo_idx, %lane;
    cvt.u64.u32 %tmp64, %wo_idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64;
    @%p_d0 st.shared.f32 [%ptr], %o0;
    @%p_d1 st.shared.f32 [%ptr + 128], %o1;
    @%p_d2 st.shared.f32 [%ptr + 256], %o2;
    @%p_d3 st.shared.f32 [%ptr + 384], %o3;

    bar.sync 0;

    setp.ge.u32 %p_oob, %r_tid, %hd;
    @%p_oob ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_fabq4_mmax:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fabq4_combine;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_fabq4_mmax;

L_fabq4_combine:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %o_tot, 0f00000000;
    mov.u32 %w, 0;
L_fabq4_cloop:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fabq4_finalize;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_fabq4_cnext;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %wo_idx, %w, 8; add.u32 %wo_idx, %wo_idx, %r_tid;
    cvt.u64.u32 %tmp64, %wo_idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64; ld.shared.f32 %ow, [%ptr];
    fma.rn.f32 %o_tot, %ow, %sw, %o_tot;
L_fabq4_cnext:
    add.u32 %w, %w, 1;
    bra L_fabq4_cloop;

L_fabq4_finalize:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %o_tot, %o_tot, %inv_l;

    @!%p_wht bra L_fabq4_store;
    // Active threads `r_tid < hd` form exact complete 32-lane warps (`hd % 32 == 0`).
    and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    mul.f32 %o_tot, %o_tot, 0f3e3504f3;

L_fabq4_store:
    cvt.u64.u32 %tmp64, %r_tid; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %o_tot;
    ret;
}

.visible .entry cipanion_flash_attn_q4_paged(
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
    .param .f32 param_scale,
    .param .u32 param_apply_wht
)
{
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_l[8];
    .shared .align 4 .f32 smem_o[2048];

    .reg .pred %p_oob, %p_t, %p_wht, %p_p0, %p_l0, %p_lpos, %p_wloop, %p_wpos;
    .reg .pred %p_d0, %p_d1, %p_d2, %p_d3;
    .reg .u32 %h, %b, %r_tid, %warp, %lane, %n_heads, %n_kv_heads, %hd, %start_pos, %batch_size, %attend_len, %apply_wht, %bit;
    .reg .u32 %kv_group, %kv_h, %t, %l_blk, %b_off, %p_blk, %phys_t, %pos_stride, %kv_base_h, %kv_off, %kv_blk_off, %qh_idx, %d, %w, %wo_idx, %nib_shift, %u;
    .reg .s32 %qi;
    .reg .b16 %sh;
    .reg .b32 %dot_b, %shfl_b;
    .reg .u64 %q_base, %kq_base, %ks_base, %vq_base, %vs_base, %out_base, %bt_base, %bt_off, %bt_ptr, %sm_base, %sl_base, %so_base;
    .reg .u64 %tmp64, %h_off, %kv_q_off, %kv_s_off, %kq_ptr, %ks_ptr, %vq_ptr, %vs_ptr, %ptr, %lane_half, %lane_fbytes;
    .reg .f32 %scale, %sc, %m_i, %l_i, %m_new, %alpha, %p_val, %diff, %dot, %shfl_v, %score, %peer_f, %sum_f, %diff_f;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3;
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
    ld.param.u32 %apply_wht, [param_apply_wht];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    setp.ge.u32 %p_oob, %h, %n_heads; @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch_size; @%p_oob ret;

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
    cvt.u64.u32 %tmp64, %qh_idx; cvt.u64.u32 %h_off, %hd; mul.lo.u64 %h_off, %tmp64, %h_off; shl.b64 %h_off, %h_off, 2;
    add.u64 %q_base, %q_base, %h_off;
    add.u64 %out_base, %out_base, %h_off;

    cvt.u64.u32 %tmp64, %lane; shl.b64 %lane_fbytes, %tmp64, 2;
    add.u64 %ptr, %q_base, %lane_fbytes;

    shr.u32 %bit, %lane, 1; cvt.u64.u32 %lane_half, %bit;
    and.b32 %nib_shift, %lane, 1; shl.b32 %nib_shift, %nib_shift, 2;

    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32; setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64; setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96; setp.lt.u32 %p_d3, %d, %hd;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p_d0 ld.global.f32 %q0, [%ptr];
    @%p_d1 ld.global.f32 %q1, [%ptr + 128];
    @%p_d2 ld.global.f32 %q2, [%ptr + 256];
    @%p_d3 ld.global.f32 %q3, [%ptr + 384];

    setp.ne.u32 %p_wht, %apply_wht, 0;
    @!%p_wht bra L_fapq4_init;

    and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %q0; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q0, %peer_f; sub.f32 %diff_f, %peer_f, %q0; selp.f32 %q0, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q1; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q1, %peer_f; sub.f32 %diff_f, %peer_f, %q1; selp.f32 %q1, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q2; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q2, %peer_f; sub.f32 %diff_f, %peer_f, %q2; selp.f32 %q2, %sum_f, %diff_f, %p_p0;
    mov.b32 %dot_b, %q3; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %q3, %peer_f; sub.f32 %diff_f, %peer_f, %q3; selp.f32 %q3, %sum_f, %diff_f, %p_p0;

    mul.f32 %q0, %q0, 0f3e3504f3;
    mul.f32 %q1, %q1, 0f3e3504f3;
    mul.f32 %q2, %q2, 0f3e3504f3;
    mul.f32 %q3, %q3, 0f3e3504f3;

L_fapq4_init:
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %m_i, 0ff1800000;
    mov.f32 %l_i, 0f00000000;
    mov.u32 %t, %warp;

L_fapq4_t_loop:
    setp.lt.u32 %p_t, %t, %attend_len;
    @!%p_t bra L_fapq4_merge_store;

    shr.u32 %l_blk, %t, 4;
    and.b32 %b_off, %t, 15;
    cvt.u64.u32 %bt_off, %l_blk; shl.b64 %bt_off, %bt_off, 2;
    add.u64 %bt_ptr, %bt_base, %bt_off;
    ld.global.u32 %p_blk, [%bt_ptr];
    shl.b32 %phys_t, %p_blk, 4;
    or.b32 %phys_t, %phys_t, %b_off;

    mad.lo.u32 %kv_off, %phys_t, %pos_stride, %kv_base_h;
    cvt.u64.u32 %kv_q_off, %kv_off; shr.b64 %kv_q_off, %kv_q_off, 1;
    shr.u32 %kv_blk_off, %kv_off, 5;
    cvt.u64.u32 %kv_s_off, %kv_blk_off; shl.b64 %kv_s_off, %kv_s_off, 1;

    add.u64 %kq_ptr, %kq_base, %kv_q_off; add.u64 %kq_ptr, %kq_ptr, %lane_half;
    add.u64 %ks_ptr, %ks_base, %kv_s_off;

    mov.f32 %dot, 0f00000000;
    @%p_d0 ld.global.b16 %sh, [%ks_ptr];     @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.u8 %u, [%kq_ptr];      @%p_d0 shr.u32 %u, %u, %nib_shift; @%p_d0 and.b32 %u, %u, 15; @%p_d0 mov.b32 %qi, %u; @%p_d0 sub.s32 %qi, %qi, 8; @%p_d0 cvt.rn.f32.s32 %kv, %qi; @%p_d0 mul.f32 %kv, %kv, %sc; @%p_d0 fma.rn.f32 %dot, %q0, %kv, %dot;
    @%p_d1 ld.global.b16 %sh, [%ks_ptr + 2]; @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.u8 %u, [%kq_ptr + 16]; @%p_d1 shr.u32 %u, %u, %nib_shift; @%p_d1 and.b32 %u, %u, 15; @%p_d1 mov.b32 %qi, %u; @%p_d1 sub.s32 %qi, %qi, 8; @%p_d1 cvt.rn.f32.s32 %kv, %qi; @%p_d1 mul.f32 %kv, %kv, %sc; @%p_d1 fma.rn.f32 %dot, %q1, %kv, %dot;
    @%p_d2 ld.global.b16 %sh, [%ks_ptr + 4]; @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.u8 %u, [%kq_ptr + 32]; @%p_d2 shr.u32 %u, %u, %nib_shift; @%p_d2 and.b32 %u, %u, 15; @%p_d2 mov.b32 %qi, %u; @%p_d2 sub.s32 %qi, %qi, 8; @%p_d2 cvt.rn.f32.s32 %kv, %qi; @%p_d2 mul.f32 %kv, %kv, %sc; @%p_d2 fma.rn.f32 %dot, %q2, %kv, %dot;
    @%p_d3 ld.global.b16 %sh, [%ks_ptr + 6]; @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.u8 %u, [%kq_ptr + 48]; @%p_d3 shr.u32 %u, %u, %nib_shift; @%p_d3 and.b32 %u, %u, 15; @%p_d3 mov.b32 %qi, %u; @%p_d3 sub.s32 %qi, %qi, 8; @%p_d3 cvt.rn.f32.s32 %kv, %qi; @%p_d3 mul.f32 %kv, %kv, %sc; @%p_d3 fma.rn.f32 %dot, %q3, %kv, %dot;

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

    add.u64 %vq_ptr, %vq_base, %kv_q_off; add.u64 %vq_ptr, %vq_ptr, %lane_half;
    add.u64 %vs_ptr, %vs_base, %kv_s_off;

    @%p_d0 mul.f32 %o0, %o0, %alpha; @%p_d0 ld.global.b16 %sh, [%vs_ptr];     @%p_d0 cvt.f32.f16 %sc, %sh; @%p_d0 ld.global.u8 %u, [%vq_ptr];      @%p_d0 shr.u32 %u, %u, %nib_shift; @%p_d0 and.b32 %u, %u, 15; @%p_d0 mov.b32 %qi, %u; @%p_d0 sub.s32 %qi, %qi, 8; @%p_d0 cvt.rn.f32.s32 %vv, %qi; @%p_d0 mul.f32 %vv, %vv, %sc; @%p_d0 fma.rn.f32 %o0, %p_val, %vv, %o0;
    @%p_d1 mul.f32 %o1, %o1, %alpha; @%p_d1 ld.global.b16 %sh, [%vs_ptr + 2]; @%p_d1 cvt.f32.f16 %sc, %sh; @%p_d1 ld.global.u8 %u, [%vq_ptr + 16]; @%p_d1 shr.u32 %u, %u, %nib_shift; @%p_d1 and.b32 %u, %u, 15; @%p_d1 mov.b32 %qi, %u; @%p_d1 sub.s32 %qi, %qi, 8; @%p_d1 cvt.rn.f32.s32 %vv, %qi; @%p_d1 mul.f32 %vv, %vv, %sc; @%p_d1 fma.rn.f32 %o1, %p_val, %vv, %o1;
    @%p_d2 mul.f32 %o2, %o2, %alpha; @%p_d2 ld.global.b16 %sh, [%vs_ptr + 4]; @%p_d2 cvt.f32.f16 %sc, %sh; @%p_d2 ld.global.u8 %u, [%vq_ptr + 32]; @%p_d2 shr.u32 %u, %u, %nib_shift; @%p_d2 and.b32 %u, %u, 15; @%p_d2 mov.b32 %qi, %u; @%p_d2 sub.s32 %qi, %qi, 8; @%p_d2 cvt.rn.f32.s32 %vv, %qi; @%p_d2 mul.f32 %vv, %vv, %sc; @%p_d2 fma.rn.f32 %o2, %p_val, %vv, %o2;
    @%p_d3 mul.f32 %o3, %o3, %alpha; @%p_d3 ld.global.b16 %sh, [%vs_ptr + 6]; @%p_d3 cvt.f32.f16 %sc, %sh; @%p_d3 ld.global.u8 %u, [%vq_ptr + 48]; @%p_d3 shr.u32 %u, %u, %nib_shift; @%p_d3 and.b32 %u, %u, 15; @%p_d3 mov.b32 %qi, %u; @%p_d3 sub.s32 %qi, %qi, 8; @%p_d3 cvt.rn.f32.s32 %vv, %qi; @%p_d3 mul.f32 %vv, %vv, %sc; @%p_d3 fma.rn.f32 %o3, %p_val, %vv, %o3;

    add.u32 %t, %t, 8;
    bra L_fapq4_t_loop;

L_fapq4_merge_store:
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 cvt.u64.u32 %tmp64, %warp; @%p_l0 shl.b64 %tmp64, %tmp64, 2;
    @%p_l0 add.u64 %ptr, %sm_base, %tmp64; @%p_l0 st.shared.f32 [%ptr], %m_i;
    @%p_l0 add.u64 %ptr, %sl_base, %tmp64; @%p_l0 st.shared.f32 [%ptr], %l_i;

    shl.b32 %wo_idx, %warp, 8; add.u32 %wo_idx, %wo_idx, %lane;
    cvt.u64.u32 %tmp64, %wo_idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64;
    @%p_d0 st.shared.f32 [%ptr], %o0;
    @%p_d1 st.shared.f32 [%ptr + 128], %o1;
    @%p_d2 st.shared.f32 [%ptr + 256], %o2;
    @%p_d3 st.shared.f32 [%ptr + 384], %o3;

    bar.sync 0;

    setp.ge.u32 %p_oob, %r_tid, %hd;
    @%p_oob ret;

    mov.f32 %m_max, 0ff1800000;
    mov.u32 %w, 0;
L_fapq4_mmax:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fapq4_combine;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    @%p_wpos max.f32 %m_max, %m_max, %mw;
    add.u32 %w, %w, 1;
    bra L_fapq4_mmax;

L_fapq4_combine:
    mov.f32 %l_tot, 0f00000000;
    mov.f32 %o_tot, 0f00000000;
    mov.u32 %w, 0;
L_fapq4_cloop:
    setp.lt.u32 %p_wloop, %w, 8;
    @!%p_wloop bra L_fapq4_finalize;
    cvt.u64.u32 %tmp64, %w; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %sl_base, %tmp64; ld.shared.f32 %lw, [%ptr];
    setp.gt.f32 %p_wpos, %lw, 0f00000000;
    @!%p_wpos bra L_fapq4_cnext;
    add.u64 %ptr, %sm_base, %tmp64; ld.shared.f32 %mw, [%ptr];
    sub.f32 %diff, %mw, %m_max; mul.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sw, %diff;
    fma.rn.f32 %l_tot, %lw, %sw, %l_tot;
    shl.b32 %wo_idx, %w, 8; add.u32 %wo_idx, %wo_idx, %r_tid;
    cvt.u64.u32 %tmp64, %wo_idx; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %so_base, %tmp64; ld.shared.f32 %ow, [%ptr];
    fma.rn.f32 %o_tot, %ow, %sw, %o_tot;
L_fapq4_cnext:
    add.u32 %w, %w, 1;
    bra L_fapq4_cloop;

L_fapq4_finalize:
    setp.gt.f32 %p_lpos, %l_tot, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @%p_lpos div.rn.f32 %inv_l, 0f3f800000, %l_tot;
    mul.f32 %o_tot, %o_tot, %inv_l;

    @!%p_wht bra L_fapq4_store;
    and.b32 %bit, %lane, 1; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 1, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 2; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 2, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 4; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 4, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 8; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 8, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    and.b32 %bit, %lane, 16; setp.eq.u32 %p_p0, %bit, 0;
    mov.b32 %dot_b, %o_tot; shfl.sync.bfly.b32 %shfl_b, %dot_b, 16, 31, 0xffffffff; mov.b32 %peer_f, %shfl_b; add.f32 %sum_f, %o_tot, %peer_f; sub.f32 %diff_f, %peer_f, %o_tot; selp.f32 %o_tot, %sum_f, %diff_f, %p_p0;
    mul.f32 %o_tot, %o_tot, 0f3e3504f3;

L_fapq4_store:
    cvt.u64.u32 %tmp64, %r_tid; shl.b64 %tmp64, %tmp64, 2;
    add.u64 %ptr, %out_base, %tmp64;
    st.global.f32 [%ptr], %o_tot;
    ret;
}
"#,
    "\0"
);
