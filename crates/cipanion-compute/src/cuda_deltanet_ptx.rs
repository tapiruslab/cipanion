//! CUDA PTX kernels for zero-sync GPU-resident **Qwen 3.5 / Qwen3-Next** hybrid models
//! (Gated DeltaNet linear attention + Gated Full Attention).

/// Null-terminated PTX 7.0 module (`sm_70+`) containing 9 kernels for GPU-resident hybrid blocks:
/// - `cipanion_zero_f32`
/// - `cipanion_split_q_gate_f32`
/// - `cipanion_mul_sigmoid_inplace_f32`
/// - `cipanion_split_2d_rows_f32`
/// - `cipanion_deltanet_beta_decay_f32`
/// - `cipanion_deltanet_conv1d_silu_f32`
/// - `cipanion_deltanet_l2_norm_qk_f32`
/// - `cipanion_gated_deltanet_step_f32`
/// - `cipanion_gated_rmsnorm_silu_f32`
pub(crate) const CIPANION_DELTANET_CUDA_PTX: &str = concat!(
    r#"
.version 7.0
.target sm_70
.address_size 64

// 1. Zero f32 buffer on device
.visible .entry cipanion_zero_f32(
    .param .u64 param_buf,
    .param .u32 param_n
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %n;
    .reg .u64 %buf, %off64, %ptr;

    ld.param.u64 %buf, [param_buf];
    ld.param.u32 %n, [param_n];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob ret;

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %buf, %off64;
    st.global.f32 [%ptr], 0f00000000;
    ret;
}

// 2. Deinterleave fused [B, n_heads, 2*head_dim] -> Q[B, n_heads, head_dim] + Gate[B, n_heads, head_dim]
.visible .entry cipanion_split_q_gate_f32(
    .param .u64 param_qg,
    .param .u64 param_q,
    .param .u64 param_gate,
    .param .u32 param_batch,
    .param .u32 param_n_heads,
    .param .u32 param_head_dim
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %batch, %n_heads, %hd, %q_dim, %total, %b, %rem, %h, %d, %src_idx;
    .reg .u64 %qg_base, %q_base, %g_base, %off64, %ptr;
    .reg .f32 %qv, %gv;

    ld.param.u64 %qg_base, [param_qg];
    ld.param.u64 %q_base, [param_q];
    ld.param.u64 %g_base, [param_gate];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %n_heads, [param_n_heads];
    ld.param.u32 %hd, [param_head_dim];

    mul.lo.u32 %q_dim, %n_heads, %hd;
    mul.lo.u32 %total, %batch, %q_dim;

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    div.u32 %b, %idx, %q_dim;
    rem.u32 %rem, %idx, %q_dim;
    div.u32 %h, %rem, %hd;
    rem.u32 %d, %rem, %hd;

    shl.b32 %src_idx, %q_dim, 1;
    mul.lo.u32 %src_idx, %b, %src_idx;
    mad.lo.u32 %src_idx, %h, %hd, %src_idx;
    mad.lo.u32 %src_idx, %h, %hd, %src_idx;
    add.u32 %src_idx, %src_idx, %d;

    cvt.u64.u32 %off64, %src_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %qg_base, %off64;
    ld.global.f32 %qv, [%ptr];

    cvt.u64.u32 %off64, %hd;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ptr, %off64;
    ld.global.f32 %gv, [%ptr];

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %q_base, %off64;
    st.global.f32 [%ptr], %qv;
    add.u64 %ptr, %g_base, %off64;
    st.global.f32 [%ptr], %gv;
    ret;
}

// 3. In-place d_out[i] *= sigmoid(d_gate[i])
.visible .entry cipanion_mul_sigmoid_inplace_f32(
    .param .u64 param_out,
    .param .u64 param_gate,
    .param .u32 param_total
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %total;
    .reg .u64 %out_base, %g_base, %off64, %p_out, %p_g;
    .reg .f32 %ov, %gv, %neg_g, %e, %denom, %sig, %res;

    ld.param.u64 %out_base, [param_out];
    ld.param.u64 %g_base, [param_gate];
    ld.param.u32 %total, [param_total];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %p_out, %out_base, %off64;
    add.u64 %p_g, %g_base, %off64;
    ld.global.f32 %ov, [%p_out];
    ld.global.f32 %gv, [%p_g];

    neg.f32 %neg_g, %gv;
    mul.f32 %neg_g, %neg_g, 0f3fb8aa3b;
    ex2.approx.f32 %e, %neg_g;
    add.f32 %denom, 0f3f800000, %e;
    div.rn.f32 %sig, 0f3f800000, %denom;
    mul.f32 %res, %ov, %sig;
    st.global.f32 [%p_out], %res;
    ret;
}

// 4. Split fused [B, src_rows] -> A[B, a_rows] + B[B, b_rows]
.visible .entry cipanion_split_2d_rows_f32(
    .param .u64 param_src,
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u32 param_batch,
    .param .u32 param_src_rows,
    .param .u32 param_a_rows,
    .param .u32 param_b_rows
)
{
    .reg .pred %p_oob, %p_in_a;
    .reg .u32 %r_ctaid, %r_tid, %idx, %batch, %src_rows, %a_rows, %b_rows, %ab_rows, %total, %b, %col, %src_idx, %dst_idx, %col_b;
    .reg .u64 %src_base, %a_base, %b_base, %off64, %ptr;
    .reg .f32 %val;

    ld.param.u64 %src_base, [param_src];
    ld.param.u64 %a_base, [param_a];
    ld.param.u64 %b_base, [param_b];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %src_rows, [param_src_rows];
    ld.param.u32 %a_rows, [param_a_rows];
    ld.param.u32 %b_rows, [param_b_rows];

    add.u32 %ab_rows, %a_rows, %b_rows;
    mul.lo.u32 %total, %batch, %ab_rows;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    div.u32 %b, %idx, %ab_rows;
    rem.u32 %col, %idx, %ab_rows;
    mad.lo.u32 %src_idx, %b, %src_rows, %col;
    cvt.u64.u32 %off64, %src_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %src_base, %off64;
    ld.global.f32 %val, [%ptr];

    setp.lt.u32 %p_in_a, %col, %a_rows;
    @%p_in_a bra L_dn_s2d_a;

    sub.u32 %col_b, %col, %a_rows;
    mad.lo.u32 %dst_idx, %b, %b_rows, %col_b;
    cvt.u64.u32 %off64, %dst_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %b_base, %off64;
    st.global.f32 [%ptr], %val;
    ret;

L_dn_s2d_a:
    mad.lo.u32 %dst_idx, %b, %a_rows, %col;
    cvt.u64.u32 %off64, %dst_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %a_base, %off64;
    st.global.f32 [%ptr], %val;
    ret;
}

// 5. Compute beta = sigmoid(beta_raw) and decay = exp(clamp(softplus(alpha_raw + dt_bias[h]) * ssm_a[h], -40, 20))
.visible .entry cipanion_deltanet_beta_decay_f32(
    .param .u64 param_beta,
    .param .u64 param_alpha,
    .param .u64 param_dt_bias,
    .param .u64 param_ssm_a,
    .param .u32 param_batch,
    .param .u32 param_n_v_heads
)
{
    .reg .pred %p_oob, %p_gt20, %p_lt_neg20;
    .reg .u32 %r_ctaid, %r_tid, %idx, %batch, %nv, %total, %h;
    .reg .u64 %beta_base, %alpha_base, %dt_base, %sa_base, %off64, %p_beta, %p_alpha, %ptr;
    .reg .f32 %b_raw, %neg_b, %eb, %den, %b_sig, %a_raw, %dt, %sa, %x, %sp, %ex, %l2, %g, %decay;

    ld.param.u64 %beta_base, [param_beta];
    ld.param.u64 %alpha_base, [param_alpha];
    ld.param.u64 %dt_base, [param_dt_bias];
    ld.param.u64 %sa_base, [param_ssm_a];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %nv, [param_n_v_heads];

    mul.lo.u32 %total, %batch, %nv;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    rem.u32 %h, %idx, %nv;

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %p_beta, %beta_base, %off64;
    add.u64 %p_alpha, %alpha_base, %off64;
    ld.global.f32 %b_raw, [%p_beta];
    ld.global.f32 %a_raw, [%p_alpha];

    neg.f32 %neg_b, %b_raw;
    mul.f32 %neg_b, %neg_b, 0f3fb8aa3b;
    ex2.approx.f32 %eb, %neg_b;
    add.f32 %den, 0f3f800000, %eb;
    div.rn.f32 %b_sig, 0f3f800000, %den;
    st.global.f32 [%p_beta], %b_sig;

    cvt.u64.u32 %off64, %h;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %dt_base, %off64;
    ld.global.f32 %dt, [%ptr];
    add.u64 %ptr, %sa_base, %off64;
    ld.global.f32 %sa, [%ptr];

    add.f32 %x, %a_raw, %dt;
    setp.gt.f32 %p_gt20, %x, 0f41a00000;
    @%p_gt20 bra L_dn_bd_use_x;
    setp.lt.f32 %p_lt_neg20, %x, 0fc1a00000;
    @%p_lt_neg20 bra L_dn_bd_exp_x;

    mul.f32 %ex, %x, 0f3fb8aa3b;
    ex2.approx.f32 %ex, %ex;
    add.f32 %ex, 0f3f800000, %ex;
    lg2.approx.f32 %l2, %ex;
    mul.f32 %sp, %l2, 0f3f317218;
    bra L_dn_bd_decay;

L_dn_bd_use_x:
    mov.f32 %sp, %x;
    bra L_dn_bd_decay;

L_dn_bd_exp_x:
    mul.f32 %ex, %x, 0f3fb8aa3b;
    ex2.approx.f32 %sp, %ex;

L_dn_bd_decay:
    mul.f32 %g, %sp, %sa;
    max.f32 %g, %g, 0fc2200000;
    min.f32 %g, %g, 0f41a00000;
    mul.f32 %ex, %g, 0f3fb8aa3b;
    ex2.approx.f32 %decay, %ex;
    st.global.f32 [%p_alpha], %decay;
    ret;
}

// 6. Causal depthwise 1D convolution + SiLU across [0..batch_size] (1 thread per channel)
.visible .entry cipanion_deltanet_conv1d_silu_f32(
    .param .u64 param_hist,
    .param .u64 param_in,
    .param .u64 param_weight,
    .param .u64 param_bias,
    .param .u64 param_out,
    .param .u32 param_conv_dim,
    .param .u32 param_d_conv,
    .param .u32 param_batch,
    .param .u32 param_has_bias
)
{
    .reg .pred %p_oob, %p_b, %p_tap, %p_hw, %p_sh, %p_bias;
    .reg .u32 %r_ctaid, %r_tid, %ch, %conv_dim, %d_conv, %hist_w, %batch, %has_bias, %b, %tap, %tap1, %hm1, %idx;
    .reg .u64 %hist_base, %in_base, %w_base, %b_base, %out_base, %ch_h_ptr, %ch_w_ptr, %ptr, %ptr2, %off64;
    .reg .f32 %acc, %hv, %wv, %in_val, %bv, %neg_a, %ea, %den, %silu_v;

    ld.param.u64 %hist_base, [param_hist];
    ld.param.u64 %in_base, [param_in];
    ld.param.u64 %w_base, [param_weight];
    ld.param.u64 %b_base, [param_bias];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %conv_dim, [param_conv_dim];
    ld.param.u32 %d_conv, [param_d_conv];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %has_bias, [param_has_bias];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %ch, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %ch, %conv_dim;
    @%p_oob ret;

    setp.eq.u32 %p_oob, %d_conv, 0;
    @%p_oob ret;
    sub.u32 %hist_w, %d_conv, 1;

    mul.lo.u32 %idx, %ch, %hist_w;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ch_h_ptr, %hist_base, %off64;

    mul.lo.u32 %idx, %ch, %d_conv;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ch_w_ptr, %w_base, %off64;

    setp.ne.u32 %p_bias, %has_bias, 0;
    mov.f32 %bv, 0f00000000;
    @!%p_bias bra L_dn_c1d_loop;
    cvt.u64.u32 %off64, %ch;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %b_base, %off64;
    ld.global.f32 %bv, [%ptr];

L_dn_c1d_loop:
    mov.u32 %b, 0;
L_dn_c1d_b:
    setp.ge.u32 %p_b, %b, %batch;
    @%p_b ret;

    mad.lo.u32 %idx, %b, %conv_dim, %ch;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %in_base, %off64;
    ld.global.f32 %in_val, [%ptr];

    mov.f32 %acc, 0f00000000;
    mov.u32 %tap, 0;
L_dn_c1d_tap:
    setp.ge.u32 %p_tap, %tap, %hist_w;
    @%p_tap bra L_dn_c1d_cur;

    cvt.u64.u32 %off64, %tap;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ch_h_ptr, %off64;
    ld.global.f32 %hv, [%ptr];
    add.u64 %ptr, %ch_w_ptr, %off64;
    ld.global.f32 %wv, [%ptr];
    fma.rn.f32 %acc, %hv, %wv, %acc;

    add.u32 %tap, %tap, 1;
    bra L_dn_c1d_tap;

L_dn_c1d_cur:
    cvt.u64.u32 %off64, %hist_w;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ch_w_ptr, %off64;
    ld.global.f32 %wv, [%ptr];
    fma.rn.f32 %acc, %in_val, %wv, %acc;

    setp.gt.u32 %p_hw, %hist_w, 0;
    @!%p_hw bra L_dn_c1d_act;

    sub.u32 %hm1, %hist_w, 1;
    mov.u32 %tap, 0;
L_dn_c1d_sh:
    setp.ge.u32 %p_sh, %tap, %hm1;
    @%p_sh bra L_dn_c1d_push;

    add.u32 %tap1, %tap, 1;
    cvt.u64.u32 %off64, %tap1; shl.b64 %off64, %off64, 2; add.u64 %ptr, %ch_h_ptr, %off64;
    ld.global.f32 %hv, [%ptr];
    cvt.u64.u32 %off64, %tap; shl.b64 %off64, %off64, 2; add.u64 %ptr, %ch_h_ptr, %off64;
    st.global.f32 [%ptr], %hv;

    add.u32 %tap, %tap, 1;
    bra L_dn_c1d_sh;

L_dn_c1d_push:
    cvt.u64.u32 %off64, %hm1;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ch_h_ptr, %off64;
    st.global.f32 [%ptr], %in_val;

L_dn_c1d_act:
    @%p_bias add.f32 %acc, %acc, %bv;
    neg.f32 %neg_a, %acc;
    mul.f32 %neg_a, %neg_a, 0f3fb8aa3b;
    ex2.approx.f32 %ea, %neg_a;
    add.f32 %den, 0f3f800000, %ea;
    div.rn.f32 %silu_v, %acc, %den;

    mad.lo.u32 %idx, %b, %conv_dim, %ch;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr2, %out_base, %off64;
    st.global.f32 [%ptr2], %silu_v;

    add.u32 %b, %b, 1;
    bra L_dn_c1d_b;
}

// 7. In-place per-head L2-normalization on Q & K heads inside conv_out
// Grid = (2 * n_k_heads, batch_size, 1), Block = 32 (head_dim <= 256)
.visible .entry cipanion_deltanet_l2_norm_qk_f32(
    .param .u64 param_conv_out,
    .param .u32 param_batch,
    .param .u32 param_conv_dim,
    .param .u32 param_n_k_heads,
    .param .u32 param_head_dim,
    .param .f32 param_eps
)
{
    .reg .pred %p_oob, %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %h_abs, %b, %lane, %batch, %conv_dim, %n_kh, %hd, %tot_h, %d, %base_idx, %ss_b, %shfl_b;
    .reg .u64 %base, %ptr, %off64;
    .reg .f32 %eps, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %ss, %shfl_v, %inv;

    ld.param.u64 %base, [param_conv_out];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %conv_dim, [param_conv_dim];
    ld.param.u32 %n_kh, [param_n_k_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.f32 %eps, [param_eps];

    mov.u32 %h_abs, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    mov.u32 %lane, %tid.x;
    shl.b32 %tot_h, %n_kh, 1;
    setp.ge.u32 %p_oob, %h_abs, %tot_h; @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch; @%p_oob ret;

    mad.lo.u32 %base_idx, %b, %conv_dim, 0;
    mad.lo.u32 %base_idx, %h_abs, %hd, %base_idx;
    add.u32 %base_idx, %base_idx, %lane;
    cvt.u64.u32 %off64, %base_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %base, %off64;

    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mov.f32 %x0, 0f00000000; mov.f32 %x1, 0f00000000; mov.f32 %x2, 0f00000000; mov.f32 %x3, 0f00000000;
    mov.f32 %x4, 0f00000000; mov.f32 %x5, 0f00000000; mov.f32 %x6, 0f00000000; mov.f32 %x7, 0f00000000;
    @%p_d0 ld.global.f32 %x0, [%ptr];
    @%p_d1 ld.global.f32 %x1, [%ptr + 128];
    @%p_d2 ld.global.f32 %x2, [%ptr + 256];
    @%p_d3 ld.global.f32 %x3, [%ptr + 384];
    @%p_d4 ld.global.f32 %x4, [%ptr + 512];
    @%p_d5 ld.global.f32 %x5, [%ptr + 640];
    @%p_d6 ld.global.f32 %x6, [%ptr + 768];
    @%p_d7 ld.global.f32 %x7, [%ptr + 896];

    mov.f32 %ss, 0f00000000;
    fma.rn.f32 %ss, %x0, %x0, %ss;
    fma.rn.f32 %ss, %x1, %x1, %ss;
    fma.rn.f32 %ss, %x2, %x2, %ss;
    fma.rn.f32 %ss, %x3, %x3, %ss;
    fma.rn.f32 %ss, %x4, %x4, %ss;
    fma.rn.f32 %ss, %x5, %x5, %ss;
    fma.rn.f32 %ss, %x6, %x6, %ss;
    fma.rn.f32 %ss, %x7, %x7, %ss;

    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;

    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;

    @%p_d0 mul.f32 %x0, %x0, %inv; @%p_d0 st.global.f32 [%ptr], %x0;
    @%p_d1 mul.f32 %x1, %x1, %inv; @%p_d1 st.global.f32 [%ptr + 128], %x1;
    @%p_d2 mul.f32 %x2, %x2, %inv; @%p_d2 st.global.f32 [%ptr + 256], %x2;
    @%p_d3 mul.f32 %x3, %x3, %inv; @%p_d3 st.global.f32 [%ptr + 384], %x3;
    @%p_d4 mul.f32 %x4, %x4, %inv; @%p_d4 st.global.f32 [%ptr + 512], %x4;
    @%p_d5 mul.f32 %x5, %x5, %inv; @%p_d5 st.global.f32 [%ptr + 640], %x5;
    @%p_d6 mul.f32 %x6, %x6, %inv; @%p_d6 st.global.f32 [%ptr + 768], %x6;
    @%p_d7 mul.f32 %x7, %x7, %inv; @%p_d7 st.global.f32 [%ptr + 896], %x7;
    ret;
}

// 8. Register-resident Gated DeltaNet recurrence across batch_size tokens
// Grid = (n_v_heads, head_dim, 1), Block = 32 (1 warp per (hv, j) state row; head_dim <= 256)
.visible .entry cipanion_gated_deltanet_step_f32(
    .param .u64 param_state,
    .param .u64 param_conv_out,
    .param .u64 param_decay,
    .param .u64 param_beta,
    .param .u64 param_out,
    .param .u32 param_batch,
    .param .u32 param_conv_dim,
    .param .u32 param_key_dim,
    .param .u32 param_value_dim,
    .param .u32 param_n_k_heads,
    .param .u32 param_n_v_heads,
    .param .u32 param_head_dim
)
{
    .reg .pred %p_oob, %p_b, %p_hi, %p_lane0, %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %hv, %j, %lane, %batch, %conv_dim, %key_dim, %val_dim, %n_kh, %n_vh, %hd, %hk, %b, %d, %idx, %shfl_b, %acc_b;
    .reg .u64 %st_base, %co_base, %dec_base, %beta_base, %out_base, %st_ptr, %q_ptr, %k_ptr, %v_ptr, %ptr, %off64, %lane64;
    .reg .f32 %hd_f, %inv_sqrt_hd, %decay, %beta_v, %v_elem, %pred, %delta, %out_acc, %shfl_v;
    .reg .f32 %s0, %s1, %s2, %s3, %s4, %s5, %s6, %s7;
    .reg .f32 %k0, %k1, %k2, %k3, %k4, %k5, %k6, %k7;
    .reg .f32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;

    ld.param.u64 %st_base, [param_state];
    ld.param.u64 %co_base, [param_conv_out];
    ld.param.u64 %dec_base, [param_decay];
    ld.param.u64 %beta_base, [param_beta];
    ld.param.u64 %out_base, [param_out];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %conv_dim, [param_conv_dim];
    ld.param.u32 %key_dim, [param_key_dim];
    ld.param.u32 %val_dim, [param_value_dim];
    ld.param.u32 %n_kh, [param_n_k_heads];
    ld.param.u32 %n_vh, [param_n_v_heads];
    ld.param.u32 %hd, [param_head_dim];

    mov.u32 %hv, %ctaid.x;
    mov.u32 %j, %ctaid.y;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %hv, %n_vh; @%p_oob ret;
    setp.ge.u32 %p_oob, %j, %hd; @%p_oob ret;

    rem.u32 %hk, %hv, %n_kh;
    cvt.rn.f32.u32 %hd_f, %hd;
    rsqrt.approx.f32 %inv_sqrt_hd, %hd_f;
    setp.gt.u32 %p_hi, %hd, 128;
    setp.eq.u32 %p_lane0, %lane, 0;

    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mad.lo.u32 %idx, %hv, %hd, %j;
    mul.lo.u32 %idx, %idx, %hd;
    add.u32 %idx, %idx, %lane;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %st_ptr, %st_base, %off64;

    mov.f32 %s0, 0f00000000; mov.f32 %s1, 0f00000000; mov.f32 %s2, 0f00000000; mov.f32 %s3, 0f00000000;
    mov.f32 %s4, 0f00000000; mov.f32 %s5, 0f00000000; mov.f32 %s6, 0f00000000; mov.f32 %s7, 0f00000000;
    @%p_d0 ld.global.f32 %s0, [%st_ptr];
    @%p_d1 ld.global.f32 %s1, [%st_ptr + 128];
    @%p_d2 ld.global.f32 %s2, [%st_ptr + 256];
    @%p_d3 ld.global.f32 %s3, [%st_ptr + 384];
    @!%p_hi bra L_dn_gd_loop_init;
    @%p_d4 ld.global.f32 %s4, [%st_ptr + 512];
    @%p_d5 ld.global.f32 %s5, [%st_ptr + 640];
    @%p_d6 ld.global.f32 %s6, [%st_ptr + 768];
    @%p_d7 ld.global.f32 %s7, [%st_ptr + 896];

L_dn_gd_loop_init:
    cvt.u64.u32 %lane64, %lane;
    mov.u32 %b, 0;
L_dn_gd_b:
    setp.ge.u32 %p_b, %b, %batch;
    @%p_b bra L_dn_gd_store;

    mad.lo.u32 %idx, %b, %n_vh, %hv;
    cvt.u64.u32 %off64, %idx; shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %dec_base, %off64;  ld.global.f32 %decay, [%ptr];
    add.u64 %ptr, %beta_base, %off64; ld.global.f32 %beta_v, [%ptr];

    mul.lo.u32 %idx, %b, %conv_dim;
    mad.lo.u32 %idx, %hk, %hd, %idx;
    add.u32 %idx, %idx, %lane;
    cvt.u64.u32 %off64, %idx; shl.b64 %off64, %off64, 2;
    add.u64 %q_ptr, %co_base, %off64;

    cvt.u64.u32 %off64, %key_dim; shl.b64 %off64, %off64, 2;
    add.u64 %k_ptr, %q_ptr, %off64;

    mul.lo.u32 %idx, %b, %conv_dim;
    shl.b32 %d, %key_dim, 1;
    add.u32 %idx, %idx, %d;
    mad.lo.u32 %idx, %hv, %hd, %idx;
    add.u32 %idx, %idx, %j;
    cvt.u64.u32 %off64, %idx; shl.b64 %off64, %off64, 2;
    add.u64 %v_ptr, %co_base, %off64;
    ld.global.f32 %v_elem, [%v_ptr];

    // Pass 1: scale state by decay & compute pred = dot(state_row, k_head)
    mov.f32 %pred, 0f00000000;
    @%p_d0 mul.f32 %s0, %s0, %decay; @%p_d0 ld.global.f32 %k0, [%k_ptr];       @%p_d0 fma.rn.f32 %pred, %s0, %k0, %pred;
    @%p_d1 mul.f32 %s1, %s1, %decay; @%p_d1 ld.global.f32 %k1, [%k_ptr + 128]; @%p_d1 fma.rn.f32 %pred, %s1, %k1, %pred;
    @%p_d2 mul.f32 %s2, %s2, %decay; @%p_d2 ld.global.f32 %k2, [%k_ptr + 256]; @%p_d2 fma.rn.f32 %pred, %s2, %k2, %pred;
    @%p_d3 mul.f32 %s3, %s3, %decay; @%p_d3 ld.global.f32 %k3, [%k_ptr + 384]; @%p_d3 fma.rn.f32 %pred, %s3, %k3, %pred;
    @!%p_hi bra L_dn_gd_red_pred;
    @%p_d4 mul.f32 %s4, %s4, %decay; @%p_d4 ld.global.f32 %k4, [%k_ptr + 512]; @%p_d4 fma.rn.f32 %pred, %s4, %k4, %pred;
    @%p_d5 mul.f32 %s5, %s5, %decay; @%p_d5 ld.global.f32 %k5, [%k_ptr + 640]; @%p_d5 fma.rn.f32 %pred, %s5, %k5, %pred;
    @%p_d6 mul.f32 %s6, %s6, %decay; @%p_d6 ld.global.f32 %k6, [%k_ptr + 768]; @%p_d6 fma.rn.f32 %pred, %s6, %k6, %pred;
    @%p_d7 mul.f32 %s7, %s7, %decay; @%p_d7 ld.global.f32 %k7, [%k_ptr + 896]; @%p_d7 fma.rn.f32 %pred, %s7, %k7, %pred;

L_dn_gd_red_pred:
    mov.b32 %acc_b, %pred; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %pred, %pred, %shfl_v;
    mov.b32 %acc_b, %pred; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %pred, %pred, %shfl_v;
    mov.b32 %acc_b, %pred; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %pred, %pred, %shfl_v;
    mov.b32 %acc_b, %pred; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %pred, %pred, %shfl_v;
    mov.b32 %acc_b, %pred; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %pred, %pred, %shfl_v;

    sub.f32 %delta, %v_elem, %pred;
    mul.f32 %delta, %delta, %beta_v;

    // Pass 2: s += delta * k & out_acc = dot(s, q_head)
    mov.f32 %out_acc, 0f00000000;
    @%p_d0 fma.rn.f32 %s0, %delta, %k0, %s0; @%p_d0 ld.global.f32 %q0, [%q_ptr];       @%p_d0 fma.rn.f32 %out_acc, %s0, %q0, %out_acc;
    @%p_d1 fma.rn.f32 %s1, %delta, %k1, %s1; @%p_d1 ld.global.f32 %q1, [%q_ptr + 128]; @%p_d1 fma.rn.f32 %out_acc, %s1, %q1, %out_acc;
    @%p_d2 fma.rn.f32 %s2, %delta, %k2, %s2; @%p_d2 ld.global.f32 %q2, [%q_ptr + 256]; @%p_d2 fma.rn.f32 %out_acc, %s2, %q2, %out_acc;
    @%p_d3 fma.rn.f32 %s3, %delta, %k3, %s3; @%p_d3 ld.global.f32 %q3, [%q_ptr + 384]; @%p_d3 fma.rn.f32 %out_acc, %s3, %q3, %out_acc;
    @!%p_hi bra L_dn_gd_red_out;
    @%p_d4 fma.rn.f32 %s4, %delta, %k4, %s4; @%p_d4 ld.global.f32 %q4, [%q_ptr + 512]; @%p_d4 fma.rn.f32 %out_acc, %s4, %q4, %out_acc;
    @%p_d5 fma.rn.f32 %s5, %delta, %k5, %s5; @%p_d5 ld.global.f32 %q5, [%q_ptr + 640]; @%p_d5 fma.rn.f32 %out_acc, %s5, %q5, %out_acc;
    @%p_d6 fma.rn.f32 %s6, %delta, %k6, %s6; @%p_d6 ld.global.f32 %q6, [%q_ptr + 768]; @%p_d6 fma.rn.f32 %out_acc, %s6, %q6, %out_acc;
    @%p_d7 fma.rn.f32 %s7, %delta, %k7, %s7; @%p_d7 ld.global.f32 %q7, [%q_ptr + 896]; @%p_d7 fma.rn.f32 %out_acc, %s7, %q7, %out_acc;

L_dn_gd_red_out:
    mov.b32 %acc_b, %out_acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %out_acc, %out_acc, %shfl_v;
    mov.b32 %acc_b, %out_acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %out_acc, %out_acc, %shfl_v;
    mov.b32 %acc_b, %out_acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %out_acc, %out_acc, %shfl_v;
    mov.b32 %acc_b, %out_acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %out_acc, %out_acc, %shfl_v;
    mov.b32 %acc_b, %out_acc; shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %out_acc, %out_acc, %shfl_v;

    @!%p_lane0 bra L_dn_gd_next_b;
    mul.f32 %out_acc, %out_acc, %inv_sqrt_hd;
    mul.lo.u32 %idx, %b, %val_dim;
    mad.lo.u32 %idx, %hv, %hd, %idx;
    add.u32 %idx, %idx, %j;
    cvt.u64.u32 %off64, %idx; shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %out_base, %off64;
    st.global.f32 [%ptr], %out_acc;

L_dn_gd_next_b:
    add.u32 %b, %b, 1;
    bra L_dn_gd_b;

L_dn_gd_store:
    @%p_d0 st.global.f32 [%st_ptr], %s0;
    @%p_d1 st.global.f32 [%st_ptr + 128], %s1;
    @%p_d2 st.global.f32 [%st_ptr + 256], %s2;
    @%p_d3 st.global.f32 [%st_ptr + 384], %s3;
    @!%p_hi bra L_dn_gd_done;
    @%p_d4 st.global.f32 [%st_ptr + 512], %s4;
    @%p_d5 st.global.f32 [%st_ptr + 640], %s5;
    @%p_d6 st.global.f32 [%st_ptr + 768], %s6;
    @%p_d7 st.global.f32 [%st_ptr + 896], %s7;
L_dn_gd_done:
    ret;
}

// 9. Per-head RMSNorm (optional) * SiLU(z)
// Grid = (n_v_heads, batch_size, 1), Block = 32 (head_dim <= 256)
.visible .entry cipanion_gated_rmsnorm_silu_f32(
    .param .u64 param_out,
    .param .u64 param_z,
    .param .u64 param_norm_w,
    .param .u32 param_batch,
    .param .u32 param_n_v_heads,
    .param .u32 param_head_dim,
    .param .u32 param_has_head_norm,
    .param .f32 param_eps
)
{
    .reg .pred %p_oob, %p_hi, %p_norm, %p_d0, %p_d1, %p_d2, %p_d3, %p_d4, %p_d5, %p_d6, %p_d7;
    .reg .u32 %h, %b, %lane, %batch, %nv, %hd, %has_n, %d, %idx, %ss_b, %shfl_b;
    .reg .u64 %out_base, %z_base, %w_base, %o_ptr, %z_ptr, %w_ptr, %off64, %lane64;
    .reg .f32 %eps, %hd_f, %ss, %shfl_v, %inv, %neg_z, %ez, %den, %sig;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;
    .reg .f32 %z0, %z1, %z2, %z3, %z4, %z5, %z6, %z7;
    .reg .f32 %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7;

    ld.param.u64 %out_base, [param_out];
    ld.param.u64 %z_base, [param_z];
    ld.param.u64 %w_base, [param_norm_w];
    ld.param.u32 %batch, [param_batch];
    ld.param.u32 %nv, [param_n_v_heads];
    ld.param.u32 %hd, [param_head_dim];
    ld.param.u32 %has_n, [param_has_head_norm];
    ld.param.f32 %eps, [param_eps];

    mov.u32 %h, %ctaid.x;
    mov.u32 %b, %ctaid.y;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p_oob, %h, %nv; @%p_oob ret;
    setp.ge.u32 %p_oob, %b, %batch; @%p_oob ret;

    setp.gt.u32 %p_hi, %hd, 128;
    setp.ne.u32 %p_norm, %has_n, 0;
    cvt.rn.f32.u32 %hd_f, %hd;

    setp.lt.u32 %p_d0, %lane, %hd;
    add.u32 %d, %lane, 32;  setp.lt.u32 %p_d1, %d, %hd;
    add.u32 %d, %lane, 64;  setp.lt.u32 %p_d2, %d, %hd;
    add.u32 %d, %lane, 96;  setp.lt.u32 %p_d3, %d, %hd;
    add.u32 %d, %lane, 128; setp.lt.u32 %p_d4, %d, %hd;
    add.u32 %d, %lane, 160; setp.lt.u32 %p_d5, %d, %hd;
    add.u32 %d, %lane, 192; setp.lt.u32 %p_d6, %d, %hd;
    add.u32 %d, %lane, 224; setp.lt.u32 %p_d7, %d, %hd;

    mad.lo.u32 %idx, %b, %nv, %h;
    mul.lo.u32 %idx, %idx, %hd;
    add.u32 %idx, %idx, %lane;
    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %o_ptr, %out_base, %off64;
    add.u64 %z_ptr, %z_base, %off64;

    cvt.u64.u32 %lane64, %lane;
    shl.b64 %off64, %lane64, 2;
    add.u64 %w_ptr, %w_base, %off64;

    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;
    mov.f32 %z0, 0f00000000; mov.f32 %z1, 0f00000000; mov.f32 %z2, 0f00000000; mov.f32 %z3, 0f00000000;
    mov.f32 %z4, 0f00000000; mov.f32 %z5, 0f00000000; mov.f32 %z6, 0f00000000; mov.f32 %z7, 0f00000000;
    @%p_d0 ld.global.f32 %o0, [%o_ptr];
    @%p_d1 ld.global.f32 %o1, [%o_ptr + 128];
    @%p_d2 ld.global.f32 %o2, [%o_ptr + 256];
    @%p_d3 ld.global.f32 %o3, [%o_ptr + 384];
    @%p_d0 ld.global.f32 %z0, [%z_ptr];
    @%p_d1 ld.global.f32 %z1, [%z_ptr + 128];
    @%p_d2 ld.global.f32 %z2, [%z_ptr + 256];
    @%p_d3 ld.global.f32 %z3, [%z_ptr + 384];
    @!%p_hi bra L_dn_grs_norm_chk;
    @%p_d4 ld.global.f32 %o4, [%o_ptr + 512];
    @%p_d5 ld.global.f32 %o5, [%o_ptr + 640];
    @%p_d6 ld.global.f32 %o6, [%o_ptr + 768];
    @%p_d7 ld.global.f32 %o7, [%o_ptr + 896];
    @%p_d4 ld.global.f32 %z4, [%z_ptr + 512];
    @%p_d5 ld.global.f32 %z5, [%z_ptr + 640];
    @%p_d6 ld.global.f32 %z6, [%z_ptr + 768];
    @%p_d7 ld.global.f32 %z7, [%z_ptr + 896];

L_dn_grs_norm_chk:
    @!%p_norm bra L_dn_grs_silu;

    mov.f32 %ss, 0f00000000;
    fma.rn.f32 %ss, %o0, %o0, %ss; fma.rn.f32 %ss, %o1, %o1, %ss;
    fma.rn.f32 %ss, %o2, %o2, %ss; fma.rn.f32 %ss, %o3, %o3, %ss;
    fma.rn.f32 %ss, %o4, %o4, %ss; fma.rn.f32 %ss, %o5, %o5, %ss;
    fma.rn.f32 %ss, %o6, %o6, %ss; fma.rn.f32 %ss, %o7, %o7, %ss;

    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 16, 31, 0xffffffff; mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 8, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 4, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 2, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;
    mov.b32 %ss_b, %ss; shfl.sync.bfly.b32 %shfl_b, %ss_b, 1, 31, 0xffffffff;  mov.b32 %shfl_v, %shfl_b; add.f32 %ss, %ss, %shfl_v;

    div.rn.f32 %ss, %ss, %hd_f;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;

    @%p_d0 ld.global.f32 %w0, [%w_ptr];       @%p_d0 mul.f32 %o0, %o0, %inv; @%p_d0 mul.f32 %o0, %o0, %w0;
    @%p_d1 ld.global.f32 %w1, [%w_ptr + 128]; @%p_d1 mul.f32 %o1, %o1, %inv; @%p_d1 mul.f32 %o1, %o1, %w1;
    @%p_d2 ld.global.f32 %w2, [%w_ptr + 256]; @%p_d2 mul.f32 %o2, %o2, %inv; @%p_d2 mul.f32 %o2, %o2, %w2;
    @%p_d3 ld.global.f32 %w3, [%w_ptr + 384]; @%p_d3 mul.f32 %o3, %o3, %inv; @%p_d3 mul.f32 %o3, %o3, %w3;
    @!%p_hi bra L_dn_grs_silu;
    @%p_d4 ld.global.f32 %w4, [%w_ptr + 512]; @%p_d4 mul.f32 %o4, %o4, %inv; @%p_d4 mul.f32 %o4, %o4, %w4;
    @%p_d5 ld.global.f32 %w5, [%w_ptr + 640]; @%p_d5 mul.f32 %o5, %o5, %inv; @%p_d5 mul.f32 %o5, %o5, %w5;
    @%p_d6 ld.global.f32 %w6, [%w_ptr + 768]; @%p_d6 mul.f32 %o6, %o6, %inv; @%p_d6 mul.f32 %o6, %o6, %w6;
    @%p_d7 ld.global.f32 %w7, [%w_ptr + 896]; @%p_d7 mul.f32 %o7, %o7, %inv; @%p_d7 mul.f32 %o7, %o7, %w7;

L_dn_grs_silu:
    @%p_d0 neg.f32 %neg_z, %z0; @%p_d0 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d0 ex2.approx.f32 %ez, %neg_z; @%p_d0 add.f32 %den, 0f3f800000, %ez; @%p_d0 div.rn.f32 %sig, %z0, %den; @%p_d0 mul.f32 %o0, %o0, %sig; @%p_d0 st.global.f32 [%o_ptr], %o0;
    @%p_d1 neg.f32 %neg_z, %z1; @%p_d1 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d1 ex2.approx.f32 %ez, %neg_z; @%p_d1 add.f32 %den, 0f3f800000, %ez; @%p_d1 div.rn.f32 %sig, %z1, %den; @%p_d1 mul.f32 %o1, %o1, %sig; @%p_d1 st.global.f32 [%o_ptr + 128], %o1;
    @%p_d2 neg.f32 %neg_z, %z2; @%p_d2 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d2 ex2.approx.f32 %ez, %neg_z; @%p_d2 add.f32 %den, 0f3f800000, %ez; @%p_d2 div.rn.f32 %sig, %z2, %den; @%p_d2 mul.f32 %o2, %o2, %sig; @%p_d2 st.global.f32 [%o_ptr + 256], %o2;
    @%p_d3 neg.f32 %neg_z, %z3; @%p_d3 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d3 ex2.approx.f32 %ez, %neg_z; @%p_d3 add.f32 %den, 0f3f800000, %ez; @%p_d3 div.rn.f32 %sig, %z3, %den; @%p_d3 mul.f32 %o3, %o3, %sig; @%p_d3 st.global.f32 [%o_ptr + 384], %o3;
    @!%p_hi bra L_dn_grs_done;
    @%p_d4 neg.f32 %neg_z, %z4; @%p_d4 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d4 ex2.approx.f32 %ez, %neg_z; @%p_d4 add.f32 %den, 0f3f800000, %ez; @%p_d4 div.rn.f32 %sig, %z4, %den; @%p_d4 mul.f32 %o4, %o4, %sig; @%p_d4 st.global.f32 [%o_ptr + 512], %o4;
    @%p_d5 neg.f32 %neg_z, %z5; @%p_d5 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d5 ex2.approx.f32 %ez, %neg_z; @%p_d5 add.f32 %den, 0f3f800000, %ez; @%p_d5 div.rn.f32 %sig, %z5, %den; @%p_d5 mul.f32 %o5, %o5, %sig; @%p_d5 st.global.f32 [%o_ptr + 640], %o5;
    @%p_d6 neg.f32 %neg_z, %z6; @%p_d6 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d6 ex2.approx.f32 %ez, %neg_z; @%p_d6 add.f32 %den, 0f3f800000, %ez; @%p_d6 div.rn.f32 %sig, %z6, %den; @%p_d6 mul.f32 %o6, %o6, %sig; @%p_d6 st.global.f32 [%o_ptr + 768], %o6;
    @%p_d7 neg.f32 %neg_z, %z7; @%p_d7 mul.f32 %neg_z, %neg_z, 0f3fb8aa3b; @%p_d7 ex2.approx.f32 %ez, %neg_z; @%p_d7 add.f32 %den, 0f3f800000, %ez; @%p_d7 div.rn.f32 %sig, %z7, %den; @%p_d7 mul.f32 %o7, %o7, %sig; @%p_d7 st.global.f32 [%o_ptr + 896], %o7;
L_dn_grs_done:
    ret;
}

// 10. In-place scaled vector add: dst[i] += alpha * src[i]
.visible .entry cipanion_axpy_inplace_f32(
    .param .u64 param_dst,
    .param .u64 param_src,
    .param .f32 param_alpha,
    .param .u32 param_n
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %n;
    .reg .u64 %dst_base, %src_base, %off64, %p_dst, %p_src;
    .reg .f32 %alpha, %dval, %sval;

    ld.param.u64 %dst_base, [param_dst];
    ld.param.u64 %src_base, [param_src];
    ld.param.f32 %alpha, [param_alpha];
    ld.param.u32 %n, [param_n];

    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob ret;

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %p_dst, %dst_base, %off64;
    add.u64 %p_src, %src_base, %off64;
    ld.global.f32 %dval, [%p_dst];
    ld.global.f32 %sval, [%p_src];
    fma.rn.f32 %dval, %alpha, %sval, %dval;
    st.global.f32 [%p_dst], %dval;
    ret;
}

// 11. Gather selected token rows: dst[r, d] = src[row_ids[r], d]
.visible .entry cipanion_gather_rows_f32(
    .param .u64 param_src,
    .param .u64 param_dst,
    .param .u64 param_row_ids,
    .param .u32 param_k_tok,
    .param .u32 param_dim
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %k_tok, %dim, %total, %r, %d, %src_row, %src_idx;
    .reg .u64 %src_base, %dst_base, %ids_base, %off64, %ptr;
    .reg .f32 %val;

    ld.param.u64 %src_base, [param_src];
    ld.param.u64 %dst_base, [param_dst];
    ld.param.u64 %ids_base, [param_row_ids];
    ld.param.u32 %k_tok, [param_k_tok];
    ld.param.u32 %dim, [param_dim];

    mul.lo.u32 %total, %k_tok, %dim;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    div.u32 %r, %idx, %dim;
    rem.u32 %d, %idx, %dim;
    cvt.u64.u32 %off64, %r;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ids_base, %off64;
    ld.global.u32 %src_row, [%ptr];

    mad.lo.u32 %src_idx, %src_row, %dim, %d;
    cvt.u64.u32 %off64, %src_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %src_base, %off64;
    ld.global.f32 %val, [%ptr];

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %dst_base, %off64;
    st.global.f32 [%ptr], %val;
    ret;
}

// 12. Weighted scatter-add rows (distinct row_ids per expert): dst[row_ids[r], d] += weights[r] * src[r, d]
.visible .entry cipanion_scatter_axpy_rows_f32(
    .param .u64 param_dst,
    .param .u64 param_src,
    .param .u64 param_row_ids,
    .param .u64 param_weights,
    .param .u32 param_k_tok,
    .param .u32 param_dim
)
{
    .reg .pred %p_oob;
    .reg .u32 %r_ctaid, %r_tid, %idx, %k_tok, %dim, %total, %r, %d, %dst_row, %dst_idx;
    .reg .u64 %dst_base, %src_base, %ids_base, %w_base, %off64, %ptr, %p_dst;
    .reg .f32 %val, %w, %cur;

    ld.param.u64 %dst_base, [param_dst];
    ld.param.u64 %src_base, [param_src];
    ld.param.u64 %ids_base, [param_row_ids];
    ld.param.u64 %w_base, [param_weights];
    ld.param.u32 %k_tok, [param_k_tok];
    ld.param.u32 %dim, [param_dim];

    mul.lo.u32 %total, %k_tok, %dim;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %total;
    @%p_oob ret;

    div.u32 %r, %idx, %dim;
    rem.u32 %d, %idx, %dim;
    cvt.u64.u32 %off64, %r;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %ids_base, %off64;
    ld.global.u32 %dst_row, [%ptr];
    add.u64 %ptr, %w_base, %off64;
    ld.global.f32 %w, [%ptr];

    cvt.u64.u32 %off64, %idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %ptr, %src_base, %off64;
    ld.global.f32 %val, [%ptr];

    mad.lo.u32 %dst_idx, %dst_row, %dim, %d;
    cvt.u64.u32 %off64, %dst_idx;
    shl.b64 %off64, %off64, 2;
    add.u64 %p_dst, %dst_base, %off64;
    ld.global.f32 %cur, [%p_dst];
    fma.rn.f32 %cur, %w, %val, %cur;
    st.global.f32 [%p_dst], %cur;
    ret;
}
"#,
    "\0"
);
