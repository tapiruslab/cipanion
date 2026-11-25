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
    let hist_w = d_conv.saturating_sub(1);
    debug_assert_eq!(out.len(), channels);
    debug_assert_eq!(weight.len(), channels * d_conv);
    debug_assert_eq!(conv_history.len(), channels * hist_w);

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
        if let Some(b) = bias {
            acc += b[ch];
        }
        out[ch] = silu(acc);
    }
}

/// Executes one autoregressive step of **Qwen 3.5 / Qwen3-Next Gated DeltaNet** across all `n_v_heads`:
///
/// Matches GGML `ggml_compute_forward_gated_delta_net_one_chunk` (`ops.cpp:11416-11459`):
/// - State `M` per V-head is stored transposed as `[S_v, S_v]` (`M[j * S_v + i] = S[i][j]`)
/// - `M *= exp(g[h])`
/// - `delta[j] = (v[h, j] - dot(M[j], k[h_k])) * beta[h]`
/// - `M[j] += delta[j] * k[h_k]`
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
    let scale = 1.0 / (head_dim.max(1) as f32).sqrt();
    let repeat_group = (n_v_heads / n_k_heads.max(1)).max(1);
    let mut delta = vec![0.0f32; head_dim];

    for hv in 0..n_v_heads {
        let hk = hv / repeat_group;
        let q_h = &q[hk * head_dim..(hk + 1) * head_dim];
        let k_h = &k[hk * head_dim..(hk + 1) * head_dim];
        let v_h = &v[hv * head_dim..(hv + 1) * head_dim];
        let out_h = &mut out[hv * head_dim..(hv + 1) * head_dim];

        let state_h = &mut ssm_state[hv * head_dim * head_dim..(hv + 1) * head_dim * head_dim];
        let decay = gate_log_decay[hv].exp();
        for s in state_h.iter_mut() {
            *s *= decay;
        }

        let b_val = beta[hv];
        for j in 0..head_dim {
            let row = &state_h[j * head_dim..(j + 1) * head_dim];
            let pred = dot_f32(row, k_h);
            delta[j] = (v_h[j] - pred) * b_val;
        }

        for j in 0..head_dim {
            let d = delta[j];
            let row = &mut state_h[j * head_dim..(j + 1) * head_dim];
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
    let heads_per_group = (n_heads / n_groups.max(1)).max(1);
    for h in 0..n_heads {
        let dt_sp = softplus(dt[h]);
        let d_a = (dt_sp * a[h]).exp();
        let g = h / heads_per_group;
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
