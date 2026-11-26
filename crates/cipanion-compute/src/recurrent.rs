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
}

impl RecurrentStateCache {
    pub fn new() -> Self {
        Self {
            layers: HashMap::new(),
        }
    }

    /// Resets all recurrent convolution histories and SSM states to zero.
    pub fn clear(&mut self) {
        for state in self.layers.values_mut() {
            state.conv_history.fill(0.0);
            state.ssm_state.fill(0.0);
        }
    }

    /// Total resident memory consumed by all active recurrent states in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|s| (s.conv_history.len() + s.ssm_state.len()) * std::mem::size_of::<f32>())
            .sum()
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
    let repeat_group = (n_v_heads / n_k_heads).max(1);

    for hv in 0..n_v_heads {
        let hk = (hv / repeat_group).min(n_k_heads - 1);
        let q_h = &q[hk * head_dim..(hk + 1) * head_dim];
        let k_h = &k[hk * head_dim..(hk + 1) * head_dim];
        let v_h = &v[hv * head_dim..(hv + 1) * head_dim];
        let out_h = &mut out[hv * head_dim..(hv + 1) * head_dim];

        let state_h = &mut ssm_state[hv * state_stride..(hv + 1) * state_stride];
        let decay = gate_log_decay[hv].clamp(-40.0, 20.0).exp();
        let b_val = beta[hv];

        // Single-pass row-fused decay + delta rank-1 update + query projection (0 heap allocs!).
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
