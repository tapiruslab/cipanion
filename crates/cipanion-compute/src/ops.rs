//! Allocation-free Transformer primitive operations (RMSNorm, RoPE, SwiGLU, Softmax, Embedding).

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::quant::{dequantize_row, dot_f32, row_byte_size};

/// Rotary Position Embedding pairing convention used by different LLM families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Adjacent pairs `(2i, 2i + 1)` — used by Llama, Mistral, Mixtral.
    Interleaved,
    /// Split-half pairs `(i, i + head_dim / 2)` — used by Qwen2/Qwen3, GPT-NeoX, Gemma, DeepSeek.
    NeoX,
}

/// Frequency scaling configuration for Rotary Position Embeddings (Linear or YaRN NTK-by-parts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeScalingCfg {
    /// Context length scaling factor (`>= 1.0`, e.g., `4.0` for 4x context extension).
    pub freq_scale: f32,
    /// When `true`, enables YaRN NTK-by-parts frequency ramping and magnitude scaling (`mscale`).
    pub is_yarn: bool,
    /// Original training context length before extension (default `8192`).
    pub orig_ctx_len: usize,
    /// YaRN extrapolation mix factor (`1.0` for standard YaRN, `0.0` for pure interpolation).
    pub ext_factor: f32,
    /// YaRN attention magnitude multiplier (default `1.0`).
    pub attn_factor: f32,
    /// High-frequency beta parameter (`beta_fast`, default `32.0`).
    pub beta_fast: f32,
    /// Low-frequency beta parameter (`beta_slow`, default `1.0`).
    pub beta_slow: f32,
}

impl Default for RopeScalingCfg {
    fn default() -> Self {
        Self::linear(1.0)
    }
}

impl RopeScalingCfg {
    /// Standard unscaled or linear-scaled RoPE configuration.
    #[inline]
    pub const fn linear(freq_scale: f32) -> Self {
        Self {
            freq_scale,
            is_yarn: false,
            orig_ctx_len: 8192,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

impl RopeStyle {
    /// Selects the standard RoPE convention for a GGUF `general.architecture` string.
    pub fn for_architecture(arch: &str) -> Self {
        match arch {
            "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp"
            | "gemma" | "gemma2" | "gemma3" | "gemma3n" | "gemma4" | "gemma4-assistant"
            | "gemma-embedding" | "gemma-embedding2" | "gpt-oss" | "phi3" | "gptneox"
            | "starcoder2" | "olmo2" | "olmoe" => Self::NeoX,
            _ => Self::Interleaved,
        }
    }
}

/// Computes Root Mean Square Layer Normalization: `out[i] = (x[i] / rms(x)) * weight[i]`.
pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) -> Result<()> {
    let n = x.len();
    if out.len() != n || weight.len() != n || n == 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "rms_norm",
            expected: n,
            actual: if out.len() != n {
                out.len()
            } else {
                weight.len()
            },
        });
    }

    let ss = dot_f32(x, x);
    let inv_rms = 1.0 / ((ss / n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
    Ok(())
}

/// Computes standard Layer Normalization (used by CLIP / SigLIP / ViT vision encoders):
/// `out[i] = ((x[i] - mean) / sqrt(var + eps)) * weight[i] + bias[i]`.
pub fn layer_norm(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<()> {
    let n = x.len();
    if out.len() != n || weight.len() != n || n == 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "layer_norm",
            expected: n,
            actual: if out.len() != n {
                out.len()
            } else {
                weight.len()
            },
        });
    }
    if let Some(b) = bias
        && b.len() != n
    {
        return Err(ComputeError::DimensionMismatch {
            context: "layer_norm bias",
            expected: n,
            actual: b.len(),
        });
    }

    let inv_n = 1.0 / n as f32;
    let mean = x.iter().copied().sum::<f32>() * inv_n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_n + eps).sqrt();
    if let Some(b) = bias {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * weight[i] + b[i];
        }
    } else {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * weight[i];
        }
    }
    Ok(())
}

/// Applies in-place RMSNorm to `vec` (`n_heads * head_dim`), supporting both per-head norm weights
/// (`weight.len() == head_dim`, used by Qwen3 / Gemma-3 QK-Norm) and full-vector norm weights
/// (`weight.len() == n_heads * head_dim`, used by Cohere).
pub fn rms_norm_heads_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<()> {
    let total = n_heads.saturating_mul(head_dim);
    if vec.len() != total || head_dim == 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "rms_norm_heads_inplace vec",
            expected: total,
            actual: vec.len(),
        });
    }
    if weight.len() == head_dim {
        for h in 0..n_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            let ss = dot_f32(head, head);
            let inv_rms = 1.0 / ((ss / head_dim as f32) + eps).sqrt();
            for (v, &w) in head.iter_mut().zip(weight.iter()) {
                *v = *v * inv_rms * w;
            }
        }
        Ok(())
    } else if weight.len() == total {
        let ss = dot_f32(vec, vec);
        let inv_rms = 1.0 / ((ss / total as f32) + eps).sqrt();
        for (v, &w) in vec.iter_mut().zip(weight.iter()) {
            *v = *v * inv_rms * w;
        }
        Ok(())
    } else {
        Err(ComputeError::DimensionMismatch {
            context: "rms_norm_heads_inplace weight",
            expected: head_dim,
            actual: weight.len(),
        })
    }
}

/// Applies Gemma-2 style tanh logit soft-capping in-place: `x[i] = cap * tanh(x[i] / cap)`.
pub fn softcap_logits_inplace(logits: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    let inv_cap = 1.0 / cap;
    for v in logits.iter_mut() {
        *v = cap * (*v * inv_cap).tanh();
    }
}

/// Numerically stable in-place softmax over `logits`.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// Applies in-place unweighted RMSNorm to each head (`n_heads * head_dim`) with no learned scale.
///
/// Used by Gemma 4 / EmbeddingGemma 2 Value-RMSNorm and Llama 4 `Llama4TextL2Norm`.
pub fn rms_norm_heads_unweighted_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    let total = n_heads.saturating_mul(head_dim);
    if vec.len() != total || head_dim == 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "rms_norm_heads_unweighted_inplace",
            expected: total,
            actual: vec.len(),
        });
    }
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        let ss = dot_f32(head, head);
        let inv_rms = 1.0 / ((ss / head_dim as f32) + eps).sqrt();
        for v in head.iter_mut() {
            *v *= inv_rms;
        }
    }
    Ok(())
}

/// Applies in-place unweighted RMSNorm to a single vector.
pub fn rms_norm_unweighted_inplace(vec: &mut [f32], eps: f32) {
    if vec.is_empty() {
        return;
    }
    let ss = dot_f32(vec, vec);
    let inv_rms = 1.0 / ((ss / vec.len() as f32) + eps).sqrt();
    for v in vec.iter_mut() {
        *v *= inv_rms;
    }
}

/// Applies in-place L2 normalization per head (`x / sqrt(sum(x^2) + eps)`), used by Qwen 3.5 / Qwen3-Next Gated DeltaNet.
pub fn l2_norm_heads_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    let total = n_heads.saturating_mul(head_dim);
    if vec.len() != total || head_dim == 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "l2_norm_heads_inplace",
            expected: total,
            actual: vec.len(),
        });
    }
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        let ss = dot_f32(head, head);
        let inv_norm = 1.0 / (ss + eps).sqrt();
        for v in head.iter_mut() {
            *v *= inv_norm;
        }
    }
    Ok(())
}

/// Logistic sigmoid activation: `1 / (1 + exp(-x))`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Numerically stable softplus activation: `ln(1 + exp(x))`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Sigmoid Linear Unit activation: `x / (1 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Gaussian Error Linear Unit (tanh approximation, used by Gemma / Gemma 2 / Gemma 3 GeGLU).
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Fused in-place SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() {
        return Err(ComputeError::DimensionMismatch {
            context: "swiglu_inplace",
            expected: gate.len(),
            actual: up.len(),
        });
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    Ok(())
}

/// OpenAI `gpt-oss` clamped SwiGLU activation (`alpha = 1.702`, `limit = 7.0`):
/// `x = min(gate, limit)`, `y = clamp(up, -limit, limit)`, `out = (x / (1 + exp(-alpha * x))) * (y + 1)`.
pub fn swiglu_oai_inplace(gate: &mut [f32], up: &[f32], alpha: f32, limit: f32) -> Result<()> {
    if gate.len() != up.len() {
        return Err(ComputeError::DimensionMismatch {
            context: "swiglu_oai_inplace",
            expected: gate.len(),
            actual: up.len(),
        });
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = g.min(limit);
        let y = u.clamp(-limit, limit);
        let out_glu = x / (1.0 + (alpha * (-x)).exp());
        *g = out_glu * (y + 1.0);
    }
    Ok(())
}

/// Squared ReLU activation in-place (`relu(x)^2`, used by Nemotron-H).
pub fn relu_sqr_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// Fused in-place GeGLU activation: `gate[i] = gelu_tanh(gate[i]) * up[i]`.
pub fn geglu_inplace(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() {
        return Err(ComputeError::DimensionMismatch {
            context: "geglu_inplace",
            expected: gate.len(),
            actual: up.len(),
        });
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = gelu_tanh(*g) * u;
    }
    Ok(())
}

/// Applies Rotary Position Embeddings (RoPE) in-place across `n_heads` heads of size `head_dim`.
pub fn apply_rope_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    freq_base: f32,
    style: RopeStyle,
) -> Result<()> {
    apply_rope_scaled_inplace(vec, n_heads, head_dim, head_dim, pos, freq_base, 1.0, style)
}

/// Applies Rotary Position Embeddings (RoPE) in-place with optional partial rotary dimension
/// (`rope_dim <= head_dim`) and linear frequency scaling factor (`freq_scale`).
#[allow(clippy::too_many_arguments)]
pub fn apply_rope_scaled_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    freq_scale: f32,
    style: RopeStyle,
) -> Result<()> {
    apply_rope_yarn_inplace(
        vec,
        n_heads,
        head_dim,
        rope_dim,
        pos,
        freq_base,
        RopeScalingCfg::linear(freq_scale),
        style,
    )
}

#[inline]
fn rope_yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, freq_base: f32) -> f32 {
    let denom = 2.0 * freq_base.max(1.0001).ln();
    let ratio = (n_ctx_orig.max(1) as f32) / (n_rot.max(1e-6) * 2.0 * std::f32::consts::PI);
    (n_dims as f32) * ratio.max(1e-12).ln() / denom
}

/// Applies Rotary Position Embeddings (RoPE) in-place with full Linear or GGML YaRN NTK-by-parts
/// frequency scaling, partial rotary dimensions, and magnitude scaling (`mscale`).
#[allow(clippy::too_many_arguments)]
pub fn apply_rope_yarn_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    scaling: RopeScalingCfg,
    style: RopeStyle,
) -> Result<()> {
    let expected = n_heads.saturating_mul(head_dim);
    if vec.len() != expected {
        return Err(ComputeError::DimensionMismatch {
            context: "apply_rope_yarn_inplace",
            expected,
            actual: vec.len(),
        });
    }
    let active_dim = rope_dim.clamp(2, head_dim);
    if head_dim == 0 || head_dim % 2 != 0 || active_dim % 2 != 0 {
        return Err(ComputeError::InvalidConfig(
            "RoPE head_dim and rope_dim must be positive even integers",
        ));
    }

    let half = active_dim / 2;
    let scale = if scaling.freq_scale.is_finite() && scaling.freq_scale > 0.0 {
        scaling.freq_scale
    } else {
        1.0
    };
    let pos_f = pos as f32;
    let inv_dim = -2.0 / active_dim as f32;
    let ln_base = freq_base.ln();

    let use_yarn = scaling.is_yarn && (scale - 1.0).abs() > 1e-6;
    let (corr_low, corr_high, ext_factor, mscale) = if use_yarn {
        let orig_ctx = scaling.orig_ctx_len.max(1);
        let low = rope_yarn_corr_dim(active_dim, orig_ctx, scaling.beta_fast, freq_base)
            .floor()
            .clamp(0.0, (active_dim - 1) as f32);
        let high = rope_yarn_corr_dim(active_dim, orig_ctx, scaling.beta_slow, freq_base)
            .ceil()
            .clamp(0.0, (active_dim - 1) as f32);
        let ext = scaling.ext_factor.max(0.0);
        let attn = if scaling.attn_factor.is_finite() && scaling.attn_factor > 0.0 {
            scaling.attn_factor
        } else {
            1.0
        };
        let mag = if ext != 0.0 && scale > 1.0 {
            attn * (1.0 + 0.1 * scale.ln())
        } else {
            attn
        };
        (low, high, ext, mag)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };

    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let inv_freq = (i as f32 * inv_dim * ln_base).exp();
            let theta_extrap = pos_f * inv_freq;
            let theta_interp = theta_extrap / scale;
            let theta = if use_yarn && ext_factor != 0.0 {
                let y = ((i as f32) - corr_low) / (corr_high - corr_low).max(0.001);
                let ramp = 1.0 - y.clamp(0.0, 1.0);
                let ramp_mix = ramp * ext_factor;
                theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix
            } else {
                theta_interp
            };
            let (sin_raw, cos_raw) = theta.sin_cos();
            let sin_t = sin_raw * mscale;
            let cos_t = cos_raw * mscale;
            match style {
                RopeStyle::Interleaved => {
                    let x0 = head[2 * i];
                    let x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cos_t - x1 * sin_t;
                    head[2 * i + 1] = x0 * sin_t + x1 * cos_t;
                }
                RopeStyle::NeoX => {
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * cos_t - x1 * sin_t;
                    head[i + half] = x0 * sin_t + x1 * cos_t;
                }
            }
        }
    }

    Ok(())
}

/// Applies an exact signed relative RoPE delta rotation (`pos_new - pos_old = delta_pos`)
/// in-place to already-rotated cached Key vectors (for StreamingLLM / KV-cache context shifting).
///
/// Because RoPE is an orthogonal 2D rotation group (`R(p_old + delta) = R(delta) * R(p_old)`),
/// shifting cached Keys down by `discard` positions requires only rotating by `delta_pos = -discard`
/// with unit magnitude (`mscale = 1.0`, since YaRN magnitude scaling was already applied once).
#[allow(clippy::too_many_arguments)]
pub fn apply_rope_delta_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    delta_pos: i32,
    freq_base: f32,
    scaling: RopeScalingCfg,
    style: RopeStyle,
) -> Result<()> {
    if delta_pos == 0 {
        return Ok(());
    }
    let expected = n_heads.saturating_mul(head_dim);
    if vec.len() != expected {
        return Err(ComputeError::DimensionMismatch {
            context: "apply_rope_delta_inplace",
            expected,
            actual: vec.len(),
        });
    }
    let active_dim = rope_dim.clamp(2, head_dim);
    if head_dim == 0 || head_dim % 2 != 0 || active_dim % 2 != 0 {
        return Err(ComputeError::InvalidConfig(
            "RoPE head_dim and rope_dim must be positive even integers",
        ));
    }

    let half = active_dim / 2;
    let scale = if scaling.freq_scale.is_finite() && scaling.freq_scale > 0.0 {
        scaling.freq_scale
    } else {
        1.0
    };
    let delta_f = delta_pos as f32;
    let inv_dim = -2.0 / active_dim as f32;
    let ln_base = freq_base.ln();

    let use_yarn = scaling.is_yarn && (scale - 1.0).abs() > 1e-6;
    let (corr_low, corr_high, ext_factor) = if use_yarn {
        let orig_ctx = scaling.orig_ctx_len.max(1);
        let low = rope_yarn_corr_dim(active_dim, orig_ctx, scaling.beta_fast, freq_base)
            .floor()
            .clamp(0.0, (active_dim - 1) as f32);
        let high = rope_yarn_corr_dim(active_dim, orig_ctx, scaling.beta_slow, freq_base)
            .ceil()
            .clamp(0.0, (active_dim - 1) as f32);
        (low, high, scaling.ext_factor.max(0.0))
    } else {
        (0.0, 0.0, 0.0)
    };

    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let inv_freq = (i as f32 * inv_dim * ln_base).exp();
            let theta_extrap = delta_f * inv_freq;
            let theta_interp = theta_extrap / scale;
            let theta = if use_yarn && ext_factor != 0.0 {
                let y = ((i as f32) - corr_low) / (corr_high - corr_low).max(0.001);
                let ramp = 1.0 - y.clamp(0.0, 1.0);
                let ramp_mix = ramp * ext_factor;
                theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix
            } else {
                theta_interp
            };
            let (sin_t, cos_t) = theta.sin_cos();
            match style {
                RopeStyle::Interleaved => {
                    let x0 = head[2 * i];
                    let x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cos_t - x1 * sin_t;
                    head[2 * i + 1] = x0 * sin_t + x1 * cos_t;
                }
                RopeStyle::NeoX => {
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * cos_t - x1 * sin_t;
                    head[i + half] = x0 * sin_t + x1 * cos_t;
                }
            }
        }
    }

    Ok(())
}

/// In-place elementwise vector addition: `dst[i] += src[i]`.
pub fn add_assign(dst: &mut [f32], src: &[f32]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(ComputeError::DimensionMismatch {
            context: "add_assign",
            expected: dst.len(),
            actual: src.len(),
        });
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
    Ok(())
}

/// In-place scaled vector accumulation (AXPY): `dst[i] += scale * src[i]`.
pub fn add_scaled_assign(dst: &mut [f32], src: &[f32], scale: f32) -> Result<()> {
    if dst.len() != src.len() {
        return Err(ComputeError::DimensionMismatch {
            context: "add_scaled_assign",
            expected: dst.len(),
            actual: src.len(),
        });
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
    Ok(())
}

/// Extracts and dequantizes a single token embedding row (`token_id`) from a packed embedding table.
pub fn dequantize_embedding_row(
    table_bytes: &[u8],
    ty: GgmlType,
    hidden_dim: usize,
    token_id: usize,
    out: &mut [f32],
) -> Result<()> {
    if out.len() != hidden_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "dequantize_embedding_row",
            expected: hidden_dim,
            actual: out.len(),
        });
    }
    let stride = row_byte_size(ty, hidden_dim)?;
    let start = token_id
        .checked_mul(stride)
        .ok_or(ComputeError::InvalidConfig("token_id byte offset overflow"))?;
    let end = start
        .checked_add(stride)
        .ok_or(ComputeError::InvalidConfig("token_id end offset overflow"))?;
    let row = table_bytes
        .get(start..end)
        .ok_or(ComputeError::InvalidBufferSize {
            context: "dequantize_embedding_row",
            expected: end,
            actual: table_bytes.len(),
        })?;
    dequantize_row(row, ty, out)
}
