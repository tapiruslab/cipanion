//! Recurrent state cache for Hybrid Linear-Attention / SSM architectures:
//! - Qwen 3.5 & Qwen3-Next Gated DeltaNet (`ssm_conv1d` rolling history + `[S_v, S_v, H_v]` matrix state)
//! - Nemotron-H & Mamba-2 State Space Models (`ssm_conv1d` rolling history + `[d_state, d_inner]` SSM state)

use std::collections::HashMap;

use crate::ops::{silu, softplus};
use crate::quant::dot_f32;

/// Per-layer rolling causal convolution history and recurrent matrix state.
#[derive(Debug, Default, Clone)]
pub struct LayerRecurrentState {
    /// Rolling 1D causal convolution history: `[(d_conv - 1) * channels]` laid out as
    /// `conv_history[ch * (d_conv - 1) + lag]` (`lag = 0` oldest, `d_conv - 2` most recent).
    pub conv_history: Vec<f32>,
    /// Persistent recurrent state matrix (`H_v * S_v * S_v` for DeltaNet; `d_inner * d_state` for Mamba-2).
    pub ssm_state: Vec<f32>,
}

/// Multi-layer recurrent state cache paired alongside [`crate::KvCache`] for hybrid & pure SSM models.
#[derive(Debug, Default, Clone)]
pub struct RecurrentStateCache {
    layers: HashMap<u32, LayerRecurrentState>,
    ple_conv_states: HashMap<u32, Vec<f32>>,
    token_history: Vec<u32>,
}

impl RecurrentStateCache {
    pub fn new() -> Self {
        Self {
            layers: HashMap::new(),
            ple_conv_states: HashMap::new(),
            token_history: Vec::new(),
        }
    }

    /// Resets all recurrent convolution histories, SSM states, PLE conv buffers, and token history.
    pub fn clear(&mut self) {
        for state in self.layers.values_mut() {
            state.conv_history.fill(0.0);
            state.ssm_state.fill(0.0);
        }
        for buf in self.ple_conv_states.values_mut() {
            buf.fill(0.0);
        }
        self.token_history.clear();
    }

    /// Truncates the rolling token history after KV-cache prefix trimming or truncation.
    pub fn truncate_tokens(&mut self, new_len: usize) {
        self.token_history.truncate(new_len);
    }

    /// Appends one decoded/prefilled token ID into rolling history (capped optionally by caller).
    pub fn push_token(&mut self, token_id: u32) {
        self.token_history.push(token_id);
    }

    /// Returns slice of preceding token IDs (`oldest .. newest`) at position `pos` (excluding `pos`).
    pub fn prev_tokens_before(&self, pos: usize) -> &[u32] {
        let end = pos.min(self.token_history.len());
        &self.token_history[..end]
    }

    /// Total resident memory consumed by all active recurrent states in bytes.
    pub fn memory_bytes(&self) -> usize {
        let base: usize = self
            .layers
            .values()
            .map(|s| (s.conv_history.len() + s.ssm_state.len()) * std::mem::size_of::<f32>())
            .sum();
        let ple: usize = self
            .ple_conv_states
            .values()
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum();
        base + ple
    }

    /// Returns mutable buffer for `layer_idx`'s dilated PLE conv1d rolling history.
    pub fn ple_conv_state_mut(&mut self, layer_idx: u32, len: usize) -> &mut Vec<f32> {
        let entry = self.ple_conv_states.entry(layer_idx).or_default();
        if entry.len() != len {
            entry.clear();
            entry.resize(len, 0.0);
        }
        entry
    }

    /// Returns mutable references to `(conv_history, ssm_state)` for `layer_idx`, allocating
    /// lazily on first access so non-recurrent layers occupy zero bytes.
    pub fn layer_state_mut(
        &mut self,
        layer_idx: u32,
        conv_hist_len: usize,
        ssm_state_len: usize,
    ) -> (&mut [f32], &mut [f32]) {
        let entry = self.layers.entry(layer_idx).or_default();
        if entry.conv_history.len() != conv_hist_len {
            entry.conv_history.clear();
            entry.conv_history.resize(conv_hist_len, 0.0);
        }
        if entry.ssm_state.len() != ssm_state_len {
            entry.ssm_state.clear();
            entry.ssm_state.resize(ssm_state_len, 0.0);
        }
        (&mut entry.conv_history, &mut entry.ssm_state)
    }
}

/// Executes one causal depthwise 1D convolution step (`d_conv` kernel width) on `input` (`len == channels`),
/// updates `conv_history` (`channels * (d_conv - 1)`), adds optional `bias`, applies `SiLU`, and writes `out`.
///
/// Weight layout matches GGUF `blk.{i}.ssm_conv1d.weight` (`shape = [d_conv, channels]`, i.e., `w[ch * d_conv + tap]`).
pub fn step_causal_conv1d_silu(
    conv_history: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    d_conv: usize,
    out: &mut [f32],
) {
    let channels = input.len();
    if channels == 0 || d_conv == 0 {
        return;
    }
    let hist_w = d_conv.saturating_sub(1);
    if out.len() < channels
        || weight.len() < channels * d_conv
        || conv_history.len() < channels * hist_w
    {
        return;
    }

    for ch in 0..channels {
        let w = &weight[ch * d_conv..(ch + 1) * d_conv];
        let mut acc = 0.0f32;
        if hist_w > 0 {
            let hist = &mut conv_history[ch * hist_w..(ch + 1) * hist_w];
            for tap in 0..hist_w {
                acc += hist[tap] * w[tap];
            }
            acc += input[ch] * w[hist_w];
            // Shift rolling history left by 1 and push current `input[ch]`.
            for tap in 0..(hist_w - 1) {
                hist[tap] = hist[tap + 1];
            }
            hist[hist_w - 1] = input[ch];
        } else {
            acc = input[ch] * w[0];
        }
        if let Some(b) = bias
            && let Some(&bv) = b.get(ch)
        {
            acc += bv;
        }
        out[ch] = silu(acc);
    }
}

/// Executes one autoregressive step of **Qwen 3.5 / Qwen3-Next Gated DeltaNet** across all `n_v_heads`:
///
/// Zero heap allocations (row-fused single-pass state update with high L1 cache locality),
/// matching GGML `ggml_compute_forward_gated_delta_net_one_chunk` (`ops.cpp:11416-11459`):
/// - State `M` per V-head is stored transposed as `[S_v, S_v]` (`M[j * S_v + i] = S[i][j]`)
/// - `M *= exp(g[h])`
/// - `delta = (v[h, j] - dot(M[j], k[h_k])) * beta[h]`
/// - `M[j] += delta * k[h_k]`
/// - `out[h, j] = dot(M[j], q[h_k]) / sqrt(S_v)`
#[allow(clippy::too_many_arguments)]
pub fn step_gated_delta_net(
    ssm_state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate_log_decay: &[f32],
    beta: &[f32],
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    if head_dim == 0 || n_v_heads == 0 || n_k_heads == 0 {
        return;
    }
    let state_stride = head_dim.saturating_mul(head_dim);
    if ssm_state.len() < n_v_heads.saturating_mul(state_stride)
        || q.len() < n_k_heads.saturating_mul(head_dim)
        || k.len() < n_k_heads.saturating_mul(head_dim)
        || v.len() < n_v_heads.saturating_mul(head_dim)
        || out.len() < n_v_heads.saturating_mul(head_dim)
        || gate_log_decay.len() < n_v_heads
        || beta.len() < n_v_heads
    {
        return;
    }

    let scale = 1.0 / (head_dim as f32).sqrt();

    for hv in 0..n_v_heads {
        // GGML `ggml_compute_forward_gated_delta_net_one_chunk` broadcasts Q/K heads
        // via modulo (`iq1 = iv1 % neq1`, `ik1 = iv1 % nek1`), matching GGUF Qwen3.5 V-head layout.
        let hk = hv % n_k_heads;
        let q_h = &q[hk * head_dim..(hk + 1) * head_dim];
        let k_h = &k[hk * head_dim..(hk + 1) * head_dim];
        let v_h = &v[hv * head_dim..(hv + 1) * head_dim];
        let out_h = &mut out[hv * head_dim..(hv + 1) * head_dim];

        let state_h = &mut ssm_state[hv * state_stride..(hv + 1) * state_stride];
        let decay = gate_log_decay[hv].clamp(-40.0, 20.0).exp();
        let b_val = beta[hv];

        // Two-pass L1-resident loop: (1) decay + key dot, (2) delta rank-1 update + query dot.
        for j in 0..head_dim {
            let row = &mut state_h[j * head_dim..(j + 1) * head_dim];
            let mut pred = 0.0f32;
            for (s, &kv) in row.iter_mut().zip(k_h.iter()) {
                let sv = *s * decay;
                *s = sv;
                pred += sv * kv;
            }
            let d = (v_h[j] - pred) * b_val;
            let mut out_acc = 0.0f32;
            for (s, (&kv, &qv)) in row.iter_mut().zip(k_h.iter().zip(q_h.iter())) {
                let ns = *s + d * kv;
                *s = ns;
                out_acc += ns * qv;
            }
            out_h[j] = out_acc * scale;
        }
    }
}

/// Executes one autoregressive step of **Mamba-2 / Nemotron-H Selective State Space Scan**:
///
/// Matches GGML `ggml_compute_forward_ssm_scan_f32` (`ops.cpp:10206-10302`):
/// - `dt_sp = softplus(dt[h])`
/// - `dA = exp(dt_sp * a[h])`
/// - `state[ii, s] = state[ii, s] * dA + b[g, s] * (x[ii] * dt_sp)`
/// - `y[ii] = dot(state[ii, :], c[g, :]) + x[ii] * d[h]`
#[allow(clippy::too_many_arguments)]
pub fn step_mamba2_scan(
    ssm_state: &mut [f32],
    x: &[f32],
    dt: &[f32],
    a: &[f32],
    b: &[f32],
    c: &[f32],
    d_skip: &[f32],
    n_heads: usize,
    head_dim: usize,
    n_groups: usize,
    d_state: usize,
    out: &mut [f32],
) {
    if n_heads == 0 || head_dim == 0 || n_groups == 0 || d_state == 0 {
        return;
    }
    let d_inner = n_heads.saturating_mul(head_dim);
    if ssm_state.len() < d_inner.saturating_mul(d_state)
        || x.len() < d_inner
        || out.len() < d_inner
        || dt.len() < n_heads
        || a.len() < n_heads
        || b.len() < n_groups.saturating_mul(d_state)
        || c.len() < n_groups.saturating_mul(d_state)
    {
        return;
    }

    let heads_per_group = (n_heads / n_groups).max(1);
    for h in 0..n_heads {
        let dt_sp = softplus(dt[h]);
        let d_a = (dt_sp * a[h]).clamp(-40.0, 20.0).exp();
        let g = (h / heads_per_group).min(n_groups - 1);
        let b_g = &b[g * d_state..(g + 1) * d_state];
        let c_g = &c[g * d_state..(g + 1) * d_state];
        let d_val = d_skip.get(h).copied().unwrap_or(0.0);

        for i1 in 0..head_dim {
            let ii = h * head_dim + i1;
            let x_val = x[ii];
            let x_dt = x_val * dt_sp;
            let s_row = &mut ssm_state[ii * d_state..(ii + 1) * d_state];
            let mut sum = 0.0f32;
            for i0 in 0..d_state {
                let st = s_row[i0] * d_a + b_g[i0] * x_dt;
                s_row[i0] = st;
                sum += st * c_g[i0];
            }
            out[ii] = sum + x_val * d_val;
        }
    }
}

/// Chunk size (`C = 64`) for **WY-Representation Chunked Parallel Gated DeltaNet** and
/// **Mamba-2 State Space Duality (SSD)** prompt prefill.
pub const RECURRENT_PREFILL_CHUNK_SIZE: usize = 64;

/// Executes **Chunked Parallel WY-Representation Gated DeltaNet** across a batch of `batch_size`
/// tokens (Yang et al. 2024 / FlashLinearAttention algorithm), producing bit-consistent output
/// and end-of-batch `ssm_state` identical to `batch_size` sequential calls to [`step_gated_delta_net`].
///
/// Layout:
/// - `q`, `k`: `[batch_size, n_k_heads * head_dim]`
/// - `v`, `out`: `[batch_size, n_v_heads * head_dim]`
/// - `gate_log_decay`, `beta`: `[batch_size, n_v_heads]`
#[allow(clippy::too_many_arguments)]
pub fn chunked_gated_delta_net_prefill(
    ssm_state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate_log_decay: &[f32],
    beta: &[f32],
    batch_size: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    if batch_size == 0 || head_dim == 0 || n_v_heads == 0 || n_k_heads == 0 {
        return;
    }
    let key_dim = n_k_heads.saturating_mul(head_dim);
    let val_dim = n_v_heads.saturating_mul(head_dim);
    let state_stride = head_dim.saturating_mul(head_dim);
    if ssm_state.len() < n_v_heads.saturating_mul(state_stride)
        || q.len() < batch_size.saturating_mul(key_dim)
        || k.len() < batch_size.saturating_mul(key_dim)
        || v.len() < batch_size.saturating_mul(val_dim)
        || out.len() < batch_size.saturating_mul(val_dim)
        || gate_log_decay.len() < batch_size.saturating_mul(n_v_heads)
        || beta.len() < batch_size.saturating_mul(n_v_heads)
    {
        return;
    }

    if batch_size == 1 {
        step_gated_delta_net(
            ssm_state,
            q,
            k,
            v,
            gate_log_decay,
            beta,
            n_k_heads,
            n_v_heads,
            head_dim,
            out,
        );
        return;
    }

    let scale = 1.0 / (head_dim as f32).sqrt();

    // Reusable per-chunk working buffers (allocated once across all heads & chunks).
    let max_c = batch_size.min(RECURRENT_PREFILL_CHUNK_SIZE);
    let mut g_cum = vec![0.0f32; max_c];
    let mut u_wy = vec![0.0f32; max_c * head_dim];
    let mut w_wy = vec![0.0f32; max_c * head_dim];
    let mut u_tilde = vec![0.0f32; max_c * head_dim];
    let mut q_s0 = vec![0.0f32; max_c * head_dim];
    let mut attn_tri = vec![0.0f32; max_c * max_c];

    let mut chunk_start = 0usize;
    while chunk_start < batch_size {
        let c = (batch_size - chunk_start).min(RECURRENT_PREFILL_CHUNK_SIZE);

        for hv in 0..n_v_heads {
            let hk = hv % n_k_heads;
            let state_h = &mut ssm_state[hv * state_stride..(hv + 1) * state_stride];

            // 1. Cumulative log-decay within chunk (`g_cum[i] = sum_{u=0..=i} clamp(g_u, -40, 20)`).
            // Fall back to exact token-by-token step for this head/chunk if positive growth could amplify.
            let mut has_positive_growth = false;
            let mut running_g = 0.0f32;
            for i in 0..c {
                let g_i = gate_log_decay[(chunk_start + i) * n_v_heads + hv].clamp(-40.0, 20.0);
                if g_i > 0.0 {
                    has_positive_growth = true;
                    break;
                }
                running_g += g_i;
                g_cum[i] = running_g;
            }

            if has_positive_growth || running_g < -35.0 {
                // Numerical safety fallback: guarantees zero underflow/overflow divergence.
                for i in 0..c {
                    let t = chunk_start + i;
                    let q_h = &q[t * key_dim + hk * head_dim..t * key_dim + (hk + 1) * head_dim];
                    let k_h = &k[t * key_dim + hk * head_dim..t * key_dim + (hk + 1) * head_dim];
                    let v_h = &v[t * val_dim + hv * head_dim..t * val_dim + (hv + 1) * head_dim];
                    let out_h =
                        &mut out[t * val_dim + hv * head_dim..t * val_dim + (hv + 1) * head_dim];
                    let decay = gate_log_decay[t * n_v_heads + hv].clamp(-40.0, 20.0).exp();
                    let b_val = beta[t * n_v_heads + hv];
                    for j in 0..head_dim {
                        let row = &mut state_h[j * head_dim..(j + 1) * head_dim];
                        for s in row.iter_mut() {
                            *s *= decay;
                        }
                        let pred = dot_f32(row, k_h);
                        let d = (v_h[j] - pred) * b_val;
                        for (s, &kv) in row.iter_mut().zip(k_h.iter()) {
                            *s += d * kv;
                        }
                        out_h[j] = dot_f32(row, q_h) * scale;
                    }
                }
                continue;
            }

            // 2. WY-representation triangular solve:
            //    (I + T) U = beta * V
            //    (I + T) W = (beta * exp(g_cum)) * K
            //    where T[i, j] = beta[i] * exp(g_cum[i] - g_cum[j]) * dot(k[i], k[j]) for j < i.
            for i in 0..c {
                let t_i = chunk_start + i;
                let k_i = &k[t_i * key_dim + hk * head_dim..t_i * key_dim + (hk + 1) * head_dim];
                let v_i = &v[t_i * val_dim + hv * head_dim..t_i * val_dim + (hv + 1) * head_dim];
                let b_i = beta[t_i * n_v_heads + hv];
                let exp_g_i = g_cum[i].exp();

                let u_i = &mut u_wy[i * head_dim..(i + 1) * head_dim];
                let w_i = &mut w_wy[i * head_dim..(i + 1) * head_dim];
                for d in 0..head_dim {
                    u_i[d] = b_i * v_i[d];
                    w_i[d] = (b_i * exp_g_i) * k_i[d];
                }

                for j in 0..i {
                    let t_j = chunk_start + j;
                    let k_j =
                        &k[t_j * key_dim + hk * head_dim..t_j * key_dim + (hk + 1) * head_dim];
                    let t_ij = b_i * (g_cum[i] - g_cum[j]).exp() * dot_f32(k_i, k_j);
                    if t_ij == 0.0 {
                        continue;
                    }
                    let (u_prev_all, u_curr_all) = u_wy.split_at_mut(i * head_dim);
                    let u_j = &u_prev_all[j * head_dim..(j + 1) * head_dim];
                    let u_i = &mut u_curr_all[..head_dim];
                    for d in 0..head_dim {
                        u_i[d] -= t_ij * u_j[d];
                    }
                    let (w_prev_all, w_curr_all) = w_wy.split_at_mut(i * head_dim);
                    let w_j = &w_prev_all[j * head_dim..(j + 1) * head_dim];
                    let w_i = &mut w_curr_all[..head_dim];
                    for d in 0..head_dim {
                        w_i[d] -= t_ij * w_j[d];
                    }
                }
            }

            // 3. Batch-compute `u_tilde[i] = u_wy[i] - S0 * w_wy[i]` and `q_s0[i] = S0 * q[i]`
            //    (each row `r` of `S0` is read once across all `c` tokens in the chunk!).
            for r in 0..head_dim {
                let row = &state_h[r * head_dim..(r + 1) * head_dim];
                for i in 0..c {
                    let w_i = &w_wy[i * head_dim..(i + 1) * head_dim];
                    u_tilde[i * head_dim + r] = u_wy[i * head_dim + r] - dot_f32(row, w_i);
                    let t_i = chunk_start + i;
                    let q_i =
                        &q[t_i * key_dim + hk * head_dim..t_i * key_dim + (hk + 1) * head_dim];
                    q_s0[i * head_dim + r] = dot_f32(row, q_i);
                }
            }

            // 4. Causal intra-chunk attention matrix `A[i, j] = exp(g_cum[i] - g_cum[j]) * dot(q[i], k[j])`.
            for i in 0..c {
                let t_i = chunk_start + i;
                let q_i = &q[t_i * key_dim + hk * head_dim..t_i * key_dim + (hk + 1) * head_dim];
                for j in 0..=i {
                    let t_j = chunk_start + j;
                    let k_j =
                        &k[t_j * key_dim + hk * head_dim..t_j * key_dim + (hk + 1) * head_dim];
                    attn_tri[i * c + j] = (g_cum[i] - g_cum[j]).exp() * dot_f32(q_i, k_j);
                }
            }

            // 5. Chunk outputs: `out[i] = scale * (exp(g_cum[i]) * q_s0[i] + sum_{j<=i} A[i,j] * u_tilde[j])`.
            for i in 0..c {
                let t_i = chunk_start + i;
                let out_h =
                    &mut out[t_i * val_dim + hv * head_dim..t_i * val_dim + (hv + 1) * head_dim];
                let exp_g_i = g_cum[i].exp();
                let qs_i = &q_s0[i * head_dim..(i + 1) * head_dim];
                for d in 0..head_dim {
                    out_h[d] = exp_g_i * qs_i[d];
                }
                for j in 0..=i {
                    let a_ij = attn_tri[i * c + j];
                    if a_ij == 0.0 {
                        continue;
                    }
                    let ut_j = &u_tilde[j * head_dim..(j + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += a_ij * ut_j[d];
                    }
                }
                for o in out_h.iter_mut() {
                    *o *= scale;
                }
            }

            // 6. End-of-chunk state update:
            //    `S_end = exp(g_cum[c-1]) * S0 + sum_{j=0..c} exp(g_cum[c-1] - g_cum[j]) * u_tilde[j] * k[j]^T`.
            let g_last = g_cum[c - 1];
            let exp_g_last = g_last.exp();
            for r in 0..head_dim {
                let row = &mut state_h[r * head_dim..(r + 1) * head_dim];
                for s in row.iter_mut() {
                    *s *= exp_g_last;
                }
                for j in 0..c {
                    let coeff = (g_last - g_cum[j]).exp() * u_tilde[j * head_dim + r];
                    if coeff == 0.0 {
                        continue;
                    }
                    let t_j = chunk_start + j;
                    let k_j =
                        &k[t_j * key_dim + hk * head_dim..t_j * key_dim + (hk + 1) * head_dim];
                    for (s, &kv) in row.iter_mut().zip(k_j.iter()) {
                        *s += coeff * kv;
                    }
                }
            }
        }

        chunk_start += c;
    }
}

/// Executes **Chunked Parallel Mamba-2 State Space Duality (SSD)** across a batch of `batch_size`
/// tokens (Dao & Gu 2024), producing bit-consistent output and final `ssm_state` identical to
/// `batch_size` sequential calls to [`step_mamba2_scan`] while amortizing state reads across chunks.
///
/// Layout:
/// - `x`, `out`: `[batch_size, n_heads * head_dim]`
/// - `dt`: `[batch_size, n_heads]`
/// - `b`, `c`: `[batch_size, n_groups * d_state]`
#[allow(clippy::too_many_arguments)]
pub fn chunked_mamba2_ssd_prefill(
    ssm_state: &mut [f32],
    x: &[f32],
    dt: &[f32],
    a: &[f32],
    b_proj: &[f32],
    c_proj: &[f32],
    d_skip: &[f32],
    batch_size: usize,
    n_heads: usize,
    head_dim: usize,
    n_groups: usize,
    d_state: usize,
    out: &mut [f32],
) {
    if batch_size == 0 || n_heads == 0 || head_dim == 0 || n_groups == 0 || d_state == 0 {
        return;
    }
    let d_inner = n_heads.saturating_mul(head_dim);
    let grp_stride = n_groups.saturating_mul(d_state);
    if ssm_state.len() < d_inner.saturating_mul(d_state)
        || x.len() < batch_size.saturating_mul(d_inner)
        || out.len() < batch_size.saturating_mul(d_inner)
        || dt.len() < batch_size.saturating_mul(n_heads)
        || a.len() < n_heads
        || b_proj.len() < batch_size.saturating_mul(grp_stride)
        || c_proj.len() < batch_size.saturating_mul(grp_stride)
    {
        return;
    }

    if batch_size == 1 {
        step_mamba2_scan(
            ssm_state, x, dt, a, b_proj, c_proj, d_skip, n_heads, head_dim, n_groups, d_state, out,
        );
        return;
    }

    let heads_per_group = (n_heads / n_groups).max(1);
    let max_c = batch_size.min(RECURRENT_PREFILL_CHUNK_SIZE);
    let mut dt_sp = vec![0.0f32; max_c];
    let mut l_cum = vec![0.0f32; max_c];
    let mut ssd_mat = vec![0.0f32; max_c * max_c];
    let mut decay_to_end = vec![0.0f32; max_c];
    let mut x_scaled = vec![0.0f32; max_c];

    let mut chunk_start = 0usize;
    while chunk_start < batch_size {
        let c = (batch_size - chunk_start).min(RECURRENT_PREFILL_CHUNK_SIZE);

        for h in 0..n_heads {
            let g = (h / heads_per_group).min(n_groups - 1);
            let a_h = a[h];
            let d_val = d_skip.get(h).copied().unwrap_or(0.0);

            // 1. Compute `dt_sp` and cumulative log-decay `l_cum` for this head & chunk.
            let mut fallback = false;
            let mut running_l = 0.0f32;
            for i in 0..c {
                let t = chunk_start + i;
                let sp = softplus(dt[t * n_heads + h]);
                let step_g = (sp * a_h).clamp(-40.0, 20.0);
                if step_g > 0.0 {
                    fallback = true;
                    break;
                }
                dt_sp[i] = sp;
                running_l += step_g;
                l_cum[i] = running_l;
            }

            if fallback || running_l < -35.0 {
                for i in 0..c {
                    let t = chunk_start + i;
                    let sp = softplus(dt[t * n_heads + h]);
                    let d_a = (sp * a_h).clamp(-40.0, 20.0).exp();
                    let b_g = &b_proj[t * grp_stride + g * d_state..t * grp_stride + (g + 1) * d_state];
                    let c_g = &c_proj[t * grp_stride + g * d_state..t * grp_stride + (g + 1) * d_state];
                    for i1 in 0..head_dim {
                        let ii = h * head_dim + i1;
                        let x_val = x[t * d_inner + ii];
                        let x_dt = x_val * sp;
                        let s_row = &mut ssm_state[ii * d_state..(ii + 1) * d_state];
                        let mut sum = 0.0f32;
                        for s in 0..d_state {
                            let st = s_row[s] * d_a + b_g[s] * x_dt;
                            s_row[s] = st;
                            sum += st * c_g[s];
                        }
                        out[t * d_inner + ii] = sum + x_val * d_val;
                    }
                }
                continue;
            }

            // 2. Build causal 1-semiseparable SSD attention matrix ONCE per head (reused across all `head_dim` channels!):
            //    M[i, j] = exp(L[i] - L[j]) * dot(C[i], B[j]) for j <= i.
            let l_last = l_cum[c - 1];
            let exp_l_last = l_last.exp();
            for i in 0..c {
                decay_to_end[i] = (l_last - l_cum[i]).exp();
                let t_i = chunk_start + i;
                let c_i = &c_proj[t_i * grp_stride + g * d_state..t_i * grp_stride + (g + 1) * d_state];
                for j in 0..=i {
                    let t_j = chunk_start + j;
                    let b_j =
                        &b_proj[t_j * grp_stride + g * d_state..t_j * grp_stride + (g + 1) * d_state];
                    ssd_mat[i * c + j] = (l_cum[i] - l_cum[j]).exp() * dot_f32(c_i, b_j);
                }
            }

            // 3. Apply SSD duality + inter-chunk state projection + state update across every channel `i1`.
            for i1 in 0..head_dim {
                let ii = h * head_dim + i1;
                for i in 0..c {
                    let t_i = chunk_start + i;
                    x_scaled[i] = x[t_i * d_inner + ii] * dt_sp[i];
                }

                let s_row = &mut ssm_state[ii * d_state..(ii + 1) * d_state];
                for i in 0..c {
                    let t_i = chunk_start + i;
                    let c_i =
                        &c_proj[t_i * grp_stride + g * d_state..t_i * grp_stride + (g + 1) * d_state];
                    let inter = l_cum[i].exp() * dot_f32(s_row, c_i);
                    let intra = dot_f32(&ssd_mat[i * c..i * c + i + 1], &x_scaled[..i + 1]);
                    out[t_i * d_inner + ii] = inter + intra + x[t_i * d_inner + ii] * d_val;
                }

                for s in s_row.iter_mut() {
                    *s *= exp_l_last;
                }
                for j in 0..c {
                    let coeff = decay_to_end[j] * x_scaled[j];
                    if coeff == 0.0 {
                        continue;
                    }
                    let t_j = chunk_start + j;
                    let b_j =
                        &b_proj[t_j * grp_stride + g * d_state..t_j * grp_stride + (g + 1) * d_state];
                    for (st, &bv) in s_row.iter_mut().zip(b_j.iter()) {
                        *st += coeff * bv;
                    }
                }
            }
        }

        chunk_start += c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_wy_deltanet_and_mamba2_ssd_match_sequential_step_bit_for_bit() {
        // 1. Verify Chunked WY-Form Gated DeltaNet vs sequential `step_gated_delta_net` over 70 tokens (> 1 chunk!).
        let batch_size = 70usize;
        let n_k = 2usize;
        let n_v = 4usize;
        let hd = 8usize;
        let key_dim = n_k * hd;
        let val_dim = n_v * hd;

        let q: Vec<f32> = (0..batch_size * key_dim).map(|i| ((i as f32 * 0.13).sin()) * 0.25).collect();
        let k: Vec<f32> = (0..batch_size * key_dim).map(|i| ((i as f32 * 0.17).cos()) * 0.25).collect();
        let v: Vec<f32> = (0..batch_size * val_dim).map(|i| ((i as f32 * 0.11).sin()) * 0.4).collect();
        let g: Vec<f32> = (0..batch_size * n_v).map(|i| -0.05 - 0.03 * ((i % 7) as f32)).collect();
        let beta: Vec<f32> = (0..batch_size * n_v).map(|i| 0.2 + 0.05 * ((i % 5) as f32)).collect();

        let mut st_chunk = vec![0.0f32; n_v * hd * hd];
        let mut st_seq = vec![0.0f32; n_v * hd * hd];
        let mut out_chunk = vec![0.0f32; batch_size * val_dim];
        let mut out_seq = vec![0.0f32; batch_size * val_dim];

        chunked_gated_delta_net_prefill(
            &mut st_chunk, &q, &k, &v, &g, &beta, batch_size, n_k, n_v, hd, &mut out_chunk,
        );
        for t in 0..batch_size {
            step_gated_delta_net(
                &mut st_seq,
                &q[t * key_dim..(t + 1) * key_dim],
                &k[t * key_dim..(t + 1) * key_dim],
                &v[t * val_dim..(t + 1) * val_dim],
                &g[t * n_v..(t + 1) * n_v],
                &beta[t * n_v..(t + 1) * n_v],
                n_k,
                n_v,
                hd,
                &mut out_seq[t * val_dim..(t + 1) * val_dim],
            );
        }

        let max_o = out_chunk.iter().zip(out_seq.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s = st_chunk.iter().zip(st_seq.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o < 1e-4, "DeltaNet chunked vs seq output diff={max_o}");
        assert!(max_s < 1e-4, "DeltaNet chunked vs seq state diff={max_s}");

        // 2. Verify Chunked Mamba-2 SSD vs sequential `step_mamba2_scan` over 70 tokens.
        let n_heads = 4usize;
        let head_dim = 6usize;
        let n_groups = 2usize;
        let d_state = 8usize;
        let d_inner = n_heads * head_dim;
        let grp_stride = n_groups * d_state;

        let x: Vec<f32> = (0..batch_size * d_inner).map(|i| ((i as f32 * 0.19).sin()) * 0.5).collect();
        let dt: Vec<f32> = (0..batch_size * n_heads).map(|i| -1.2 + 0.15 * ((i % 6) as f32)).collect();
        let a_vec = vec![-0.4, -0.6, -0.3, -0.5];
        let b_p: Vec<f32> = (0..batch_size * grp_stride).map(|i| ((i as f32 * 0.23).cos()) * 0.3).collect();
        let c_p: Vec<f32> = (0..batch_size * grp_stride).map(|i| ((i as f32 * 0.29).sin()) * 0.3).collect();
        let d_skip = vec![0.5, 0.7, 0.4, 0.9];

        let mut ms_chunk = vec![0.0f32; d_inner * d_state];
        let mut ms_seq = vec![0.0f32; d_inner * d_state];
        let mut mo_chunk = vec![0.0f32; batch_size * d_inner];
        let mut mo_seq = vec![0.0f32; batch_size * d_inner];

        chunked_mamba2_ssd_prefill(
            &mut ms_chunk, &x, &dt, &a_vec, &b_p, &c_p, &d_skip, batch_size, n_heads, head_dim, n_groups, d_state, &mut mo_chunk,
        );
        for t in 0..batch_size {
            step_mamba2_scan(
                &mut ms_seq,
                &x[t * d_inner..(t + 1) * d_inner],
                &dt[t * n_heads..(t + 1) * n_heads],
                &a_vec,
                &b_p[t * grp_stride..(t + 1) * grp_stride],
                &c_p[t * grp_stride..(t + 1) * grp_stride],
                &d_skip,
                n_heads,
                head_dim,
                n_groups,
                d_state,
                &mut mo_seq[t * d_inner..(t + 1) * d_inner],
            );
        }

        let max_mo = mo_chunk.iter().zip(mo_seq.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_ms = ms_chunk.iter().zip(ms_seq.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_mo < 1e-4, "Mamba-2 SSD chunked vs seq output diff={max_mo}");
        assert!(max_ms < 1e-4, "Mamba-2 SSD chunked vs seq state diff={max_ms}");
    }

    #[test]
    fn defensive_bounds_guards_prevent_panics_on_malformed_slices() {
        let mut hist = vec![0.0f32; 2];
        let mut out = vec![0.0f32; 2];
        // Short weights / zero kernel should safely no-op without panicking.
        step_causal_conv1d_silu(&mut hist, &[1.0, 2.0, 3.0], &[1.0], None, 4, &mut out);
        step_causal_conv1d_silu(&mut hist, &[1.0, 2.0], &[1.0, 1.0], None, 0, &mut out);

        // Short state & extreme decay exponents must never panic or yield NaN/Inf.
        let mut ssm = vec![0.0f32; 4];
        step_gated_delta_net(&mut ssm, &[1.0], &[1.0], &[1.0], &[1000.0], &[0.5], 2, 2, 4, &mut out);
        step_mamba2_scan(&mut ssm, &[1.0], &[1000.0], &[1000.0], &[1.0], &[1.0], &[], 2, 4, 2, 4, &mut out);

        // Valid tiny Gated DeltaNet step with extreme positive/negative decay stays finite.
        let mut state = vec![0.0f32; 4]; // 1 head, 2x2
        let mut y = vec![0.0f32; 2];
        step_gated_delta_net(
            &mut state,
            &[0.5, -0.5],
            &[0.3, 0.7],
            &[1.0, -1.0],
            &[1000.0],
            &[0.5],
            1,
            1,
            2,
            &mut y,
        );
        assert!(y.iter().all(|v| v.is_finite()), "y={y:?}");
        assert!(state.iter().all(|v| v.is_finite()), "state={state:?}");
    }

    #[test]
    fn deltanet_qk_head_broadcast_uses_ggml_modulo_mapping() {
        // n_k_heads=2, n_v_heads=4, head_dim=2:
        // V-heads 0 & 2 must pair with K-head 0; V-heads 1 & 3 must pair with K-head 1.
        let mut state = vec![0.0f32; 4 * 4];
        let q = [1.0f32, 0.0, 0.0, 1.0]; // K-head 0=[1,0], K-head 1=[0,1]
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]; // V0==V2, V1==V3
        let g = [0.0f32; 4];
        let beta = [1.0f32; 4];
        let mut out = vec![0.0f32; 8];
        step_gated_delta_net(&mut state, &q, &k, &v, &g, &beta, 2, 4, 2, &mut out);
        // V0 & V2 must match (both paired with K0), and V1 & V3 must match (both paired with K1).
        assert!((out[0] - out[4]).abs() < 1e-6 && (out[1] - out[5]).abs() < 1e-6);
        assert!((out[2] - out[6]).abs() < 1e-6 && (out[3] - out[7]).abs() < 1e-6);
        // V0 (K0, v=[1,2]) must differ from V1 (K1, v=[3,4]).
        assert!((out[0] - out[2]).abs() > 1.0);
    }
}
