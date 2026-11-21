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

impl RopeStyle {
    /// Selects the standard RoPE convention for a GGUF `general.architecture` string.
    pub fn for_architecture(arch: &str) -> Self {
        match arch {
            "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "gemma" | "gemma2" | "gemma3"
            | "phi3" | "gptneox" | "starcoder2" | "deepseek2" | "olmo2" => Self::NeoX,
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

/// Sigmoid Linear Unit activation: `x / (1 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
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

/// Applies Rotary Position Embeddings (RoPE) in-place across `n_heads` heads of size `head_dim`.
pub fn apply_rope_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    freq_base: f32,
    style: RopeStyle,
) -> Result<()> {
    let expected = n_heads.saturating_mul(head_dim);
    if vec.len() != expected {
        return Err(ComputeError::DimensionMismatch {
            context: "apply_rope_inplace",
            expected,
            actual: vec.len(),
        });
    }
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(ComputeError::InvalidConfig(
            "RoPE head_dim must be a positive even integer",
        ));
    }

    let half = head_dim / 2;
    let pos_f = pos as f32;
    let inv_dim = -2.0 / head_dim as f32;
    let ln_base = freq_base.ln();

    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        match style {
            RopeStyle::Interleaved => {
                for i in 0..half {
                    let freq = (i as f32 * inv_dim * ln_base).exp();
                    let (sin_t, cos_t) = (pos_f * freq).sin_cos();
                    let x0 = head[2 * i];
                    let x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cos_t - x1 * sin_t;
                    head[2 * i + 1] = x0 * sin_t + x1 * cos_t;
                }
            }
            RopeStyle::NeoX => {
                for i in 0..half {
                    let freq = (i as f32 * inv_dim * ln_base).exp();
                    let (sin_t, cos_t) = (pos_f * freq).sin_cos();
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
