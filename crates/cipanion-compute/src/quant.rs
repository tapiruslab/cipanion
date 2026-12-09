//! GGML block dequantization, quantization helpers, and fused quantized dot-product kernels.
//!
//! Block byte layouts match the GGUF/GGML specification for `F32`, `F16`, `BF16`,
//! `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`.

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::float16::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::iq_quants::{
    dequantize_iq1_m, dequantize_iq1_s, dequantize_iq2_s, dequantize_iq2_xs, dequantize_iq2_xxs,
    dequantize_iq3_s, dequantize_iq3_xxs, dequantize_tq1_0, dequantize_tq2_0, dot_iq1_m,
    dot_iq1_s, dot_iq2_s, dot_iq2_xs, dot_iq2_xxs, dot_iq3_s, dot_iq3_xxs, dot_tq1_0, dot_tq2_0,
};

/// Returns `true` if `ty` is currently supported by Cipanion's dequantization & dot-product kernels.
#[inline]
pub const fn is_supported_quant(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::F64
            | GgmlType::I8
            | GgmlType::I16
            | GgmlType::I32
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q8_K
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ3_XXS
            | GgmlType::IQ1_S
            | GgmlType::IQ4_NL
            | GgmlType::IQ3_S
            | GgmlType::IQ2_S
            | GgmlType::IQ4_XS
            | GgmlType::IQ1_M
            | GgmlType::TQ1_0
            | GgmlType::TQ2_0
            | GgmlType::MXFP4
    )
}

/// Computes the exact byte stride for a single row of `n_cols` elements stored as `ty`.
pub fn row_byte_size(ty: GgmlType, n_cols: usize) -> Result<usize> {
    if !is_supported_quant(ty) {
        return Err(ComputeError::UnsupportedQuantType(ty));
    }
    let bs = ty.block_size() as usize;
    if n_cols == 0 || n_cols % bs != 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "row_byte_size (must be non-zero multiple of block_size)",
            expected: bs,
            actual: n_cols,
        });
    }
    Ok((n_cols / bs) * (ty.type_size() as usize))
}

/// Dequantizes a quantized row (`src`) of type `ty` into `dst` (`f32`).
pub fn dequantize_row(src: &[u8], ty: GgmlType, dst: &mut [f32]) -> Result<()> {
    let expected = row_byte_size(ty, dst.len())?;
    if src.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "dequantize_row",
            expected,
            actual: src.len(),
        });
    }

    match ty {
        GgmlType::F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::BF16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::F64 => {
            for (chunk, out) in src.chunks_exact(8).zip(dst.iter_mut()) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                *out = f64::from_le_bytes(arr) as f32;
            }
        }
        GgmlType::I8 => {
            for (&b, out) in src.iter().zip(dst.iter_mut()) {
                *out = (b as i8) as f32;
            }
        }
        GgmlType::I16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = i16::from_le_bytes([chunk[0], chunk[1]]) as f32;
            }
        }
        GgmlType::I32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32;
            }
        }
        GgmlType::Q4_0 => dequantize_q4_0(src, dst),
        GgmlType::Q4_1 => dequantize_q4_1(src, dst),
        GgmlType::Q5_0 => dequantize_q5_0(src, dst),
        GgmlType::Q5_1 => dequantize_q5_1(src, dst),
        GgmlType::Q8_0 => dequantize_q8_0(src, dst),
        GgmlType::Q8_1 => dequantize_q8_1(src, dst),
        GgmlType::Q2_K => dequantize_q2_k(src, dst),
        GgmlType::Q3_K => dequantize_q3_k(src, dst),
        GgmlType::Q4_K => dequantize_q4_k(src, dst),
        GgmlType::Q5_K => dequantize_q5_k(src, dst),
        GgmlType::Q6_K => dequantize_q6_k(src, dst),
        GgmlType::Q8_K => dequantize_q8_K(src, dst),
        GgmlType::IQ2_XXS => dequantize_iq2_xxs(src, dst),
        GgmlType::IQ2_XS => dequantize_iq2_xs(src, dst),
        GgmlType::IQ3_XXS => dequantize_iq3_xxs(src, dst),
        GgmlType::IQ1_S => dequantize_iq1_s(src, dst),
        GgmlType::IQ4_NL => dequantize_iq4_nl(src, dst),
        GgmlType::IQ3_S => dequantize_iq3_s(src, dst),
        GgmlType::IQ2_S => dequantize_iq2_s(src, dst),
        GgmlType::IQ4_XS => dequantize_iq4_xs(src, dst),
        GgmlType::IQ1_M => dequantize_iq1_m(src, dst),
        GgmlType::TQ1_0 => dequantize_tq1_0(src, dst),
        GgmlType::TQ2_0 => dequantize_tq2_0(src, dst),
        GgmlType::MXFP4 => dequantize_mxfp4(src, dst),
        other => return Err(ComputeError::UnsupportedQuantType(other)),
    }

    Ok(())
}

/// Computes the fused dot product `dot(dequant(row_bytes), x)` without allocating a temporary buffer.
pub fn vec_dot_row(row_bytes: &[u8], ty: GgmlType, x: &[f32]) -> Result<f32> {
    let expected = row_byte_size(ty, x.len())?;
    if row_bytes.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "vec_dot_row",
            expected,
            actual: row_bytes.len(),
        });
    }
    Ok(vec_dot_row_unchecked(row_bytes, ty, x))
}

/// Fast-path fused dot product assuming caller has already validated buffer lengths and `ty`.
#[inline]
pub(crate) fn vec_dot_row_unchecked(row_bytes: &[u8], ty: GgmlType, x: &[f32]) -> f32 {
    match ty {
        GgmlType::F32 => dot_f32_bytes(row_bytes, x),
        GgmlType::F16 => dot_f16_bytes(row_bytes, x),
        GgmlType::BF16 => dot_bf16_bytes(row_bytes, x),
        GgmlType::F64 => dot_f64_bytes(row_bytes, x),
        GgmlType::I8 => dot_i8_bytes(row_bytes, x),
        GgmlType::I16 => dot_i16_bytes(row_bytes, x),
        GgmlType::I32 => dot_i32_bytes(row_bytes, x),
        GgmlType::Q4_0 => dot_q4_0(row_bytes, x),
        GgmlType::Q4_1 => dot_q4_1(row_bytes, x),
        GgmlType::Q5_0 => dot_q5_0(row_bytes, x),
        GgmlType::Q5_1 => dot_q5_1(row_bytes, x),
        GgmlType::Q8_0 => dot_q8_0(row_bytes, x),
        GgmlType::Q8_1 => dot_q8_1(row_bytes, x),
        GgmlType::Q2_K => dot_q2_k(row_bytes, x),
        GgmlType::Q3_K => dot_q3_k(row_bytes, x),
        GgmlType::Q4_K => dot_q4_k(row_bytes, x),
        GgmlType::Q5_K => dot_q5_k(row_bytes, x),
        GgmlType::Q6_K => dot_q6_k(row_bytes, x),
        GgmlType::Q8_K => dot_q8_k(row_bytes, x),
        GgmlType::IQ2_XXS => dot_iq2_xxs(row_bytes, x),
        GgmlType::IQ2_XS => dot_iq2_xs(row_bytes, x),
        GgmlType::IQ3_XXS => dot_iq3_xxs(row_bytes, x),
        GgmlType::IQ1_S => dot_iq1_s(row_bytes, x),
        GgmlType::IQ4_NL => dot_iq4_nl(row_bytes, x),
        GgmlType::IQ3_S => dot_iq3_s(row_bytes, x),
        GgmlType::IQ2_S => dot_iq2_s(row_bytes, x),
        GgmlType::IQ4_XS => dot_iq4_xs(row_bytes, x),
        GgmlType::IQ1_M => dot_iq1_m(row_bytes, x),
        GgmlType::TQ1_0 => dot_tq1_0(row_bytes, x),
        GgmlType::TQ2_0 => dot_tq2_0(row_bytes, x),
        GgmlType::MXFP4 => dot_mxfp4(row_bytes, x),
        _ => 0.0,
    }
}

/// Computes the dot product of two equal-length `f32` slices, using AVX-512F, AVX2+FMA, or ARM64 NEON when available.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 32
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: Guarded by runtime CPU feature detection (`avx512f` + `fma`).
            return unsafe { dot_f32_avx512f(a, b) };
        }
        if a.len() >= 16
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if a.len() >= 8 {
            // SAFETY: NEON is baseline on all `aarch64` targets.
            return unsafe { dot_f32_neon(a, b) };
        }
    }

    dot_f32_scalar(a, b)
}

#[inline]
pub(crate) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_intrinsics;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_intrinsics;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_f32_avx512f(a: &[f32], b: &[f32]) -> f32 {
    use x86_intrinsics::*;

    let n = a.len().min(b.len());
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`, so both 512-bit unaligned loads are strictly in-bounds.
        unsafe {
            let va0 = _mm512_loadu_ps(pa.add(i));
            let vb0 = _mm512_loadu_ps(pb.add(i));
            acc0 = _mm512_fmadd_ps(va0, vb0, acc0);

            let va1 = _mm512_loadu_ps(pa.add(i + 16));
            let vb1 = _mm512_loadu_ps(pb.add(i + 16));
            acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
        }
        i += 32;
    }

    acc0 = _mm512_add_ps(acc0, acc1);

    if i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let va = _mm512_loadu_ps(pa.add(i));
            let vb = _mm512_loadu_ps(pb.add(i));
            acc0 = _mm512_fmadd_ps(va, vb, acc0);
        }
        i += 16;
    }

    let mut total = _mm512_reduce_add_ps(acc0);
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: x86_intrinsics::__m256) -> f32 {
    use x86_intrinsics::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use x86_intrinsics::*;

    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so all unaligned 256-bit loads are strictly in-bounds.
        unsafe {
            let va0 = _mm256_loadu_ps(pa.add(i));
            let vb0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

            let va1 = _mm256_loadu_ps(pa.add(i + 8));
            let vb1 = _mm256_loadu_ps(pb.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }

    acc0 = _mm256_add_ps(acc0, acc1);

    if i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let va = _mm256_loadu_ps(pa.add(i));
            let vb = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }

    let mut total = unsafe { hsum256_ps(acc0) };

    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };

    while i + 8 <= n {
        unsafe {
            let va0 = vld1q_f32(pa.add(i));
            let vb0 = vld1q_f32(pb.add(i));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            let va1 = vld1q_f32(pa.add(i + 4));
            let vb1 = vld1q_f32(pb.add(i + 4));
            acc1 = vfmaq_f32(acc1, va1, vb1);
        }
        i += 8;
    }
    let mut total = unsafe { vaddvq_f32(vaddq_f32(acc0, acc1)) };
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// Quantizes `src` (multiple of 32 floats) into GGML `Q8_0` blocks (34 bytes per 32 elements).
pub fn quantize_f32_to_q8_0(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::Q8_0, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_q8_0",
            expected,
            actual: dst.len(),
        });
    }

    for (block_f32, block_out) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let mut amax = 0.0f32;
        for &v in block_f32 {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_bits = f32_to_f16(d).to_le_bytes();
        block_out[0] = d_bits[0];
        block_out[1] = d_bits[1];
        for (j, &v) in block_f32.iter().enumerate() {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            block_out[2 + j] = q as u8;
        }
    }
    Ok(())
}

/// Quantizes `src` (multiple of 32 floats) into GGML `Q4_0` blocks (18 bytes per 32 elements).
pub fn quantize_f32_to_q4_0(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::Q4_0, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_q4_0",
            expected,
            actual: dst.len(),
        });
    }

    for (block_f32, block_out) in src.chunks_exact(32).zip(dst.chunks_exact_mut(18)) {
        let mut max_v = 0.0f32;
        let mut amax = 0.0f32;
        for &v in block_f32 {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_v = v;
            }
        }
        let d = max_v / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_bits = f32_to_f16(d).to_le_bytes();
        block_out[0] = d_bits[0];
        block_out[1] = d_bits[1];

        for j in 0..16 {
            let x0 = block_f32[j] * id;
            let x1 = block_f32[j + 16] * id;
            let q0 = (x0 + 8.5).floor().clamp(0.0, 15.0) as u8;
            let q1 = (x1 + 8.5).floor().clamp(0.0, 15.0) as u8;
            block_out[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    Ok(())
}

/// Quantizes `src` into IEEE-754 half-precision (`F16`, 2 bytes per element).
pub fn quantize_f32_to_f16(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::F16, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_f16",
            expected,
            actual: dst.len(),
        });
    }
    for (&v, out) in src.iter().zip(dst.chunks_exact_mut(2)) {
        let bits = f32_to_f16(v).to_le_bytes();
        out[0] = bits[0];
        out[1] = bits[1];
    }
    Ok(())
}

/// Packs 8×6-bit scales and mins into the 12-byte `Q4_K`/`Q5_K` header matching [`get_scale_min_k4`].
#[inline]
fn pack_scale_min_k4(sc: &[u8; 8], m: &[u8; 8], scales_out: &mut [u8]) {
    scales_out.fill(0);
    for j in 0..4 {
        scales_out[j] = sc[j] & 63;
        scales_out[j + 4] = m[j] & 63;
    }
    for j in 4..8 {
        scales_out[j + 4] = (sc[j] & 0x0F) | ((m[j] & 0x0F) << 4);
        scales_out[j - 4] |= (sc[j] >> 4) << 6;
        scales_out[j] |= (m[j] >> 4) << 6;
    }
}

/// Quantizes `src` (multiple of 256 floats) into GGML `Q4_K` super-blocks (144 bytes per 256 elems).
pub fn quantize_f32_to_q4_k(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::Q4_K, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_q4_k",
            expected,
            actual: dst.len(),
        });
    }

    for (blk_f32, blk_out) in src.chunks_exact(256).zip(dst.chunks_exact_mut(144)) {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let sub = &blk_f32[j * 32..j * 32 + 32];
            let mut min_v = 0.0f32;
            let mut max_v = f32::NEG_INFINITY;
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let span = (max_v - min_v).max(0.0);
            let s = span / 15.0;
            let m = (-min_v).max(0.0);
            sub_scales[j] = s;
            sub_mins[j] = m;
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let d = max_scale / 63.0;
        let dmin = max_min / 63.0;
        let d_bits = f32_to_f16(d);
        let dmin_bits = f32_to_f16(dmin);
        let d_eff = f16_to_f32(d_bits);
        let dmin_eff = f16_to_f32(dmin_bits);
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dmin = if dmin_eff != 0.0 { 1.0 / dmin_eff } else { 0.0 };

        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            m[j] = (sub_mins[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        blk_out[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk_out[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
        pack_scale_min_k4(&sc, &m, &mut blk_out[4..16]);

        let qs = &mut blk_out[16..144];
        for chunk in 0..4 {
            let is = chunk * 2;
            let d1 = d_eff * sc[is] as f32;
            let min1 = dmin_eff * m[is] as f32;
            let d2 = d_eff * sc[is + 1] as f32;
            let min2 = dmin_eff * m[is + 1] as f32;
            let id1 = if d1 != 0.0 { 1.0 / d1 } else { 0.0 };
            let id2 = if d2 != 0.0 { 1.0 / d2 } else { 0.0 };
            let base = chunk * 64;
            let q_slice = &mut qs[chunk * 32..chunk * 32 + 32];
            for l in 0..32 {
                let q1 = ((blk_f32[base + l] + min1) * id1).round().clamp(0.0, 15.0) as u8;
                let q2 = ((blk_f32[base + 32 + l] + min2) * id2)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                q_slice[l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
            }
        }
    }
    Ok(())
}

/// Quantizes `src` (multiple of 256 floats) into GGML `Q5_K` super-blocks (176 bytes per 256 elems).
pub fn quantize_f32_to_q5_k(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::Q5_K, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_q5_k",
            expected,
            actual: dst.len(),
        });
    }

    for (blk_f32, blk_out) in src.chunks_exact(256).zip(dst.chunks_exact_mut(176)) {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let sub = &blk_f32[j * 32..j * 32 + 32];
            let mut min_v = 0.0f32;
            let mut max_v = f32::NEG_INFINITY;
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let span = (max_v - min_v).max(0.0);
            let s = span / 31.0;
            let m = (-min_v).max(0.0);
            sub_scales[j] = s;
            sub_mins[j] = m;
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let d = max_scale / 63.0;
        let dmin = max_min / 63.0;
        let d_bits = f32_to_f16(d);
        let dmin_bits = f32_to_f16(dmin);
        let d_eff = f16_to_f32(d_bits);
        let dmin_eff = f16_to_f32(dmin_bits);
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dmin = if dmin_eff != 0.0 { 1.0 / dmin_eff } else { 0.0 };

        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            m[j] = (sub_mins[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        blk_out[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk_out[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
        pack_scale_min_k4(&sc, &m, &mut blk_out[4..16]);

        let (qh, qs) = blk_out[16..176].split_at_mut(32);
        qh.fill(0);
        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let d1 = d_eff * sc[is] as f32;
            let min1 = dmin_eff * m[is] as f32;
            let d2 = d_eff * sc[is + 1] as f32;
            let min2 = dmin_eff * m[is + 1] as f32;
            let id1 = if d1 != 0.0 { 1.0 / d1 } else { 0.0 };
            let id2 = if d2 != 0.0 { 1.0 / d2 } else { 0.0 };
            let base = chunk * 64;
            let q_slice = &mut qs[chunk * 32..chunk * 32 + 32];
            for l in 0..32 {
                let q1 = ((blk_f32[base + l] + min1) * id1).round().clamp(0.0, 31.0) as u8;
                let q2 = ((blk_f32[base + 32 + l] + min2) * id2)
                    .round()
                    .clamp(0.0, 31.0) as u8;
                if q1 >= 16 {
                    qh[l] |= u1;
                }
                if q2 >= 16 {
                    qh[l] |= u2;
                }
                q_slice[l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
            }
        }
    }
    Ok(())
}

/// Quantizes `src` (multiple of 256 floats) into GGML `Q6_K` super-blocks (210 bytes per 256 elems).
pub fn quantize_f32_to_q6_k(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::Q6_K, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_q6_k",
            expected,
            actual: dst.len(),
        });
    }

    for (blk_f32, blk_out) in src.chunks_exact(256).zip(dst.chunks_exact_mut(210)) {
        let mut sub_scales = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        for sb in 0..16 {
            let mut amax = 0.0f32;
            for &v in &blk_f32[sb * 16..sb * 16 + 16] {
                amax = amax.max(v.abs());
            }
            let s = amax / 31.0;
            sub_scales[sb] = s;
            if s > max_scale {
                max_scale = s;
            }
        }
        let d = max_scale / 127.0;
        let d_bits = f32_to_f16(d);
        let d_eff = f16_to_f32(d_bits);
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };

        let mut sc_i8 = [0i8; 16];
        for sb in 0..16 {
            sc_i8[sb] = (sub_scales[sb] * inv_d).round().clamp(0.0, 127.0) as i8;
            blk_out[192 + sb] = sc_i8[sb] as u8;
        }
        blk_out[208..210].copy_from_slice(&d_bits.to_le_bytes());

        let (ql, qh_rest) = blk_out[0..192].split_at_mut(128);
        for half in 0..2 {
            let ql_h = &mut ql[half * 64..half * 64 + 64];
            let qh_h = &mut qh_rest[half * 32..half * 32 + 32];
            let sc_h = &sc_i8[half * 8..half * 8 + 8];
            let y_base = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let s1 = d_eff * sc_h[is] as f32;
                let s2 = d_eff * sc_h[is + 2] as f32;
                let s3 = d_eff * sc_h[is + 4] as f32;
                let s4 = d_eff * sc_h[is + 6] as f32;

                let q1 = if s1 != 0.0 {
                    ((blk_f32[y_base + l] / s1).round() as i32 + 32).clamp(0, 63) as u8
                } else {
                    32
                };
                let q2 = if s2 != 0.0 {
                    ((blk_f32[y_base + l + 32] / s2).round() as i32 + 32).clamp(0, 63) as u8
                } else {
                    32
                };
                let q3 = if s3 != 0.0 {
                    ((blk_f32[y_base + l + 64] / s3).round() as i32 + 32).clamp(0, 63) as u8
                } else {
                    32
                };
                let q4 = if s4 != 0.0 {
                    ((blk_f32[y_base + l + 96] / s4).round() as i32 + 32).clamp(0, 63) as u8
                } else {
                    32
                };

                ql_h[l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                ql_h[l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                qh_h[l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
    }
    Ok(())
}

/// Finds the nearest `KVALUES_IQ4NL` centroid index (`0..16`) for target value `x / dl`.
#[inline]
fn nearest_iq4nl_index(scaled_val: f32) -> u8 {
    let mut best_idx = 0usize;
    let mut best_err = f32::MAX;
    for (idx, &k) in KVALUES_IQ4NL.iter().enumerate() {
        let diff = (scaled_val - (k as f32)).abs();
        if diff < best_err {
            best_err = diff;
            best_idx = idx;
        }
    }
    best_idx as u8
}

/// Quantizes `src` (multiple of 256 floats) into GGML `IQ4_XS` super-blocks (136 bytes per 256 elems).
pub fn quantize_f32_to_iq4_xs(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let expected = row_byte_size(GgmlType::IQ4_XS, src.len())?;
    if dst.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "quantize_f32_to_iq4_xs",
            expected,
            actual: dst.len(),
        });
    }

    for (blk_f32, blk_out) in src.chunks_exact(256).zip(dst.chunks_exact_mut(136)) {
        let mut sub_scales = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        for ib in 0..8 {
            let mut amax = 0.0f32;
            for &v in &blk_f32[ib * 32..ib * 32 + 32] {
                amax = amax.max(v.abs());
            }
            let s = amax / 120.0;
            sub_scales[ib] = s;
            if s > max_scale {
                max_scale = s;
            }
        }

        let d = max_scale / 31.0;
        let d_bits = f32_to_f16(d);
        let d_eff = f16_to_f32(d_bits);
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };

        blk_out[0..2].copy_from_slice(&d_bits.to_le_bytes());
        let mut scales_h: u16 = 0;
        let mut scales_l = [0u8; 4];

        for ib in 0..8 {
            let ls_signed = (sub_scales[ib] * inv_d).round().clamp(0.0, 31.0) as i32;
            let ls = (ls_signed + 32) as u8;
            scales_l[ib / 2] |= (ls & 0x0F) << (4 * (ib % 2));
            scales_h |= (((ls >> 4) & 3) as u16) << (2 * ib);

            let dl = d_eff * (ls as i32 - 32) as f32;
            let inv_dl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            let sub = &blk_f32[ib * 32..ib * 32 + 32];
            let q_sub = &mut blk_out[8 + ib * 16..8 + ib * 16 + 16];
            for j in 0..16 {
                let q0 = if dl != 0.0 {
                    nearest_iq4nl_index(sub[j] * inv_dl)
                } else {
                    8
                };
                let q1 = if dl != 0.0 {
                    nearest_iq4nl_index(sub[j + 16] * inv_dl)
                } else {
                    8
                };
                q_sub[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        blk_out[2..4].copy_from_slice(&scales_h.to_le_bytes());
        blk_out[4..8].copy_from_slice(&scales_l);
    }
    Ok(())
}

/// Quantizes a single `f32` row into any supported output quantization [`GgmlType`].
pub fn quantize_row(src: &[f32], dst: &mut [u8], ty: GgmlType) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            let expected = row_byte_size(GgmlType::F32, src.len())?;
            if dst.len() != expected {
                return Err(ComputeError::InvalidBufferSize {
                    context: "quantize_row(F32)",
                    expected,
                    actual: dst.len(),
                });
            }
            for (v, out) in src.iter().zip(dst.chunks_exact_mut(4)) {
                out.copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        GgmlType::F16 => quantize_f32_to_f16(src, dst),
        GgmlType::Q8_0 => quantize_f32_to_q8_0(src, dst),
        GgmlType::Q4_0 => quantize_f32_to_q4_0(src, dst),
        GgmlType::Q4_K => quantize_f32_to_q4_k(src, dst),
        GgmlType::Q5_K => quantize_f32_to_q5_k(src, dst),
        GgmlType::Q6_K => quantize_f32_to_q6_k(src, dst),
        GgmlType::IQ4_XS => quantize_f32_to_iq4_xs(src, dst),
        other => Err(ComputeError::UnsupportedQuantType(other)),
    }
}

// ---------------------------------------------------------------------------
// Dequantization implementations
// ---------------------------------------------------------------------------

fn dequantize_q4_0(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            let byte = qs[j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            out[j] = lo as f32 * d;
            out[j + 16] = hi as f32 * d;
        }
    }
}

fn dequantize_q4_1(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(20).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        for j in 0..16 {
            let byte = qs[j];
            out[j] = (byte & 0x0F) as f32 * d + m;
            out[j + 16] = (byte >> 4) as f32 * d + m;
        }
    }
}

fn dequantize_q5_0(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(22).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let x0 = (((byte & 0x0F) as u32 | xh0) as i32) - 16;
            let x1 = (((byte >> 4) as u32 | xh1) as i32) - 16;
            out[j] = x0 as f32 * d;
            out[j + 16] = x1 as f32 * d;
        }
    }
}

fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        for j in 0..32 {
            out[j] = (qs[j] as i8) as f32 * d;
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(144).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let base = chunk * 64;
            for l in 0..32 {
                let byte = q_slice[l];
                out[base + l] = d1 * (byte & 0x0F) as f32 - min1;
                out[base + 32 + l] = d2 * (byte >> 4) as f32 - min2;
            }
        }
    }
}

fn dequantize_q5_k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(176).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let base = chunk * 64;
            for l in 0..32 {
                let byte = q_slice[l];
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[base + l] = d1 * ((byte & 0x0F) + h1) as f32 - min1;
                out[base + 32 + l] = d2 * ((byte >> 4) + h2) as f32 - min2;
            }
        }
    }
}

fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(210).zip(dst.chunks_exact_mut(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

        for half in 0..2 {
            let ql_h = &ql[half * 64..half * 64 + 64];
            let qh_h = &qh[half * 32..half * 32 + 32];
            let sc_h = &scales[half * 8..half * 8 + 8];
            let y_base = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let qh_byte = qh_h[l];
                let q1 = (((ql_h[l] & 0x0F) | ((qh_byte & 3) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_byte >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_byte >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_byte >> 6) & 3) << 4)) as i32) - 32;

                out[y_base + l] = d * (sc_h[is] as i8) as f32 * q1 as f32;
                out[y_base + l + 32] = d * (sc_h[is + 2] as i8) as f32 * q2 as f32;
                out[y_base + l + 64] = d * (sc_h[is + 4] as i8) as f32 * q3 as f32;
                out[y_base + l + 96] = d * (sc_h[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused quantized dot-product kernels (zero temporary allocation)
// ---------------------------------------------------------------------------

fn dot_f32_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    // Fast zero-copy path when `row_bytes` is 4-byte aligned on little-endian CPUs.
    #[cfg(target_endian = "little")]
    {
        if (row_bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0 {
            // SAFETY: `row_bytes` is 4-byte aligned, has length `x.len() * 4`, and is little-endian.
            let w = unsafe { std::slice::from_raw_parts(row_bytes.as_ptr() as *const f32, x.len()) };
            return dot_f32(w, x);
        }
    }

    let mut acc = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
        acc += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
    }
    acc
}

fn dot_f16_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if x.len() >= 16
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma` + `f16c`).
            return unsafe { dot_f16_avx2_f16c(row_bytes, x) };
        }
    }
    dot_f16_scalar(row_bytes, x)
}

pub(crate) fn dot_f16_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    let n = x.len();
    while i + 4 <= n {
        let b = i * 2;
        s0 += f16_to_f32(u16::from_le_bytes([row_bytes[b], row_bytes[b + 1]])) * x[i];
        s1 += f16_to_f32(u16::from_le_bytes([row_bytes[b + 2], row_bytes[b + 3]])) * x[i + 1];
        s2 += f16_to_f32(u16::from_le_bytes([row_bytes[b + 4], row_bytes[b + 5]])) * x[i + 2];
        s3 += f16_to_f32(u16::from_le_bytes([row_bytes[b + 6], row_bytes[b + 7]])) * x[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let b = i * 2;
        sum += f16_to_f32(u16::from_le_bytes([row_bytes[b], row_bytes[b + 1]])) * x[i];
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_f16_avx2_f16c(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let n = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let pb = row_bytes.as_ptr();
    let px = x.as_ptr();

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so `2 * (i + 16)` bytes and `i + 16` floats are in-bounds.
        unsafe {
            let h0 = _mm_loadu_si128(pb.add(i * 2) as *const __m128i);
            let f0 = _mm256_cvtph_ps(h0);
            let x0 = _mm256_loadu_ps(px.add(i));
            acc0 = _mm256_fmadd_ps(f0, x0, acc0);

            let h1 = _mm_loadu_si128(pb.add((i + 8) * 2) as *const __m128i);
            let f1 = _mm256_cvtph_ps(h1);
            let x1 = _mm256_loadu_ps(px.add(i + 8));
            acc1 = _mm256_fmadd_ps(f1, x1, acc1);
        }
        i += 16;
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    let mut total = unsafe { hsum256_ps(acc0) };
    while i < n {
        let b = i * 2;
        total += f16_to_f32(u16::from_le_bytes([row_bytes[b], row_bytes[b + 1]])) * x[i];
        i += 1;
    }
    total
}

fn dot_bf16_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if x.len() >= 16
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_bf16_avx2_fma(row_bytes, x) };
        }
    }
    dot_bf16_scalar(row_bytes, x)
}

pub(crate) fn dot_bf16_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    let n = x.len();
    while i + 4 <= n {
        let b = i * 2;
        s0 += bf16_to_f32(u16::from_le_bytes([row_bytes[b], row_bytes[b + 1]])) * x[i];
        s1 += bf16_to_f32(u16::from_le_bytes([row_bytes[b + 2], row_bytes[b + 3]])) * x[i + 1];
        s2 += bf16_to_f32(u16::from_le_bytes([row_bytes[b + 4], row_bytes[b + 5]])) * x[i + 2];
        s3 += bf16_to_f32(u16::from_le_bytes([row_bytes[b + 6], row_bytes[b + 7]])) * x[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let b = i * 2;
        sum += bf16_to_f32(u16::from_le_bytes([row_bytes[b], row_bytes[b + 1]])) * x[i];
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let n = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let pb = row_bytes.as_ptr();
    let px = x.as_ptr();

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so `2 * (i + 16)` bytes and `i + 16` floats are in-bounds.
        unsafe {
            let b0 = _mm_loadu_si128(pb.add(i * 2) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            let x0 = _mm256_loadu_ps(px.add(i));
            acc0 = _mm256_fmadd_ps(f0, x0, acc0);

            let b1 = _mm_loadu_si128(pb.add((i + 8) * 2) as *const __m128i);
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            let x1 = _mm256_loadu_ps(px.add(i + 8));
            acc1 = _mm256_fmadd_ps(f1, x1, acc1);
        }
        i += 16;
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    let mut total = unsafe { hsum256_ps(acc0) };
    while i < n {
        let b = i * 2;
        total += bf16_to_f32(u16::from_le_bytes([row_bytes[b], row_bytes[b + 1]])) * x[i];
        i += 1;
    }
    total
}

fn dot_q4_0(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx512f` + `fma`).
            return unsafe { dot_q4_0_avx512f(row_bytes, x) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q4_0_avx2_fma(row_bytes, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all `aarch64` targets.
        return unsafe { dot_q4_0_neon(row_bytes, x) };
    }
    #[allow(unreachable_code)]
    dot_q4_0_scalar(row_bytes, x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_q4_0_avx512f(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm512_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    for (blk, xb) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm512_set1_ps(d);
        unsafe {
            let bytes = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, mask_low), bias_8);
            let hi_i8 = _mm_sub_epi8(
                _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_low),
                bias_8,
            );
            let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
            let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
            let x0 = _mm512_loadu_ps(xb.as_ptr());
            let x1 = _mm512_loadu_ps(xb.as_ptr().add(16));
            let s_blk = _mm512_fmadd_ps(q0, x0, _mm512_mul_ps(q1, x1));
            acc = _mm512_fmadd_ps(s_blk, vd, acc);
        }
    }

    _mm512_reduce_add_ps(acc)
}

pub(crate) fn dot_q4_0_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            let lo = ((byte & 0x0F) as i32 - 8) as f32;
            let hi = ((byte >> 4) as i32 - 8) as f32;
            sum0 += lo * xb[j];
            sum1 += hi * xb[j + 16];
        }
        total += (sum0 + sum1) * d;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let minus8 = _mm_set1_epi8(8);

    for (blk, xb) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(d);

        // SAFETY: `blk` is 18 bytes (`[2..18]` is 16 bytes) and `xb` is 32 floats.
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo128 = _mm_sub_epi8(_mm_and_si128(raw128, mask_low), minus8);
            let hi128 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low), minus8);

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo128, 8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi128, 8)));

            let xp = xb.as_ptr();
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            let s01 = _mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1));
            let s23 = _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3));
            let s_blk = _mm256_add_ps(s01, s23);
            acc = _mm256_fmadd_ps(s_blk, vd, acc);
        }
    }

    unsafe { hsum256_ps(acc) }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_q4_0_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = unsafe { vdupq_n_f32(0.0) };
    let mask_low = unsafe { vdupq_n_u8(0x0F) };
    let minus8 = unsafe { vdupq_n_s8(-8) };

    for (blk, xb) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        unsafe {
            let raw = vld1q_u8(blk.as_ptr().add(2));
            let lo_s8 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_low)), minus8);
            let hi_s8 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), minus8);

            let lo_low16 = vmovl_s8(vget_low_s8(lo_s8));
            let lo_high16 = vmovl_s8(vget_high_s8(lo_s8));
            let hi_low16 = vmovl_s8(vget_low_s8(hi_s8));
            let hi_high16 = vmovl_s8(vget_high_s8(hi_s8));

            let xp = xb.as_ptr();
            let mut bsum = vdupq_n_f32(0.0);
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_low16))),
                vld1q_f32(xp),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_low16))),
                vld1q_f32(xp.add(4)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_high16))),
                vld1q_f32(xp.add(8)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_high16))),
                vld1q_f32(xp.add(12)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_low16))),
                vld1q_f32(xp.add(16)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_low16))),
                vld1q_f32(xp.add(20)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_high16))),
                vld1q_f32(xp.add(24)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_high16))),
                vld1q_f32(xp.add(28)),
            );

            acc = vfmaq_n_f32(acc, bsum, d);
        }
    }
    unsafe { vaddvq_f32(acc) }
}

fn dot_q4_1(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q4_1_avx2_fma(row_bytes, x) };
        }
    }
    dot_q4_1_scalar(row_bytes, x)
}

pub(crate) fn dot_q4_1_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(20).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        let mut qsum = 0.0f32;
        let mut xsum = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            let x0 = xb[j];
            let x1 = xb[j + 16];
            qsum += (byte & 0x0F) as f32 * x0 + (byte >> 4) as f32 * x1;
            xsum += x0 + x1;
        }
        total += qsum * d + xsum * m;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_1_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);

    for (blk, xb) in row_bytes.chunks_exact(20).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let vd = _mm256_set1_ps(d);
        let vm = _mm256_set1_ps(m);

        // SAFETY: `blk` is 20 bytes (`[4..20]` is 16 bytes) and `xb` is 32 floats.
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(4) as *const __m128i);
            let lo128 = _mm_and_si128(raw128, mask_low);
            let hi128 = _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low);

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo128, 8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi128, 8)));

            let xp = xb.as_ptr();
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            let s01 = _mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1));
            let s23 = _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3));
            let qsum = _mm256_add_ps(s01, s23);
            let xsum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));

            acc = _mm256_fmadd_ps(qsum, vd, acc);
            acc = _mm256_fmadd_ps(xsum, vm, acc);
        }
    }

    unsafe { hsum256_ps(acc) }
}

fn dot_q5_0(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q5_0_avx2_fma(row_bytes, x) };
        }
    }
    dot_q5_0_scalar(row_bytes, x)
}

pub(crate) fn dot_q5_0_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(22).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = ((((byte & 0x0F) as u32 | xh0) as i32) - 16) as f32;
            let q1 = ((((byte >> 4) as u32 | xh1) as i32) - 16) as f32;
            sum0 += q0 * xb[j];
            sum1 += q1 * xb[j + 16];
        }
        total += (sum0 + sum1) * d;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_0_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let bit16 = _mm_set1_epi8(0x10);
    let minus16 = _mm_set1_epi8(16);
    let bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);

    for (blk, xb) in row_bytes.chunks_exact(22).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(d);

        // SAFETY: `blk` is 22 bytes (`[6..22]` is 16 bytes) and `xb` is 32 floats.
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
            let qh_lo = _mm_unpacklo_epi64(
                _mm_set1_epi8(blk[2] as i8),
                _mm_set1_epi8(blk[3] as i8),
            );
            let qh_hi = _mm_unpacklo_epi64(
                _mm_set1_epi8(blk[4] as i8),
                _mm_set1_epi8(blk[5] as i8),
            );
            let h_lo = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_lo, bit_mask), bit_mask),
                bit16,
            );
            let h_hi = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_hi, bit_mask), bit_mask),
                bit16,
            );

            let lo128 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw128, mask_low), h_lo), minus16);
            let hi128 = _mm_sub_epi8(
                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low), h_hi),
                minus16,
            );

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo128, 8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi128, 8)));

            let xp = xb.as_ptr();
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            let s01 = _mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1));
            let s23 = _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3));
            let s_blk = _mm256_add_ps(s01, s23);
            acc = _mm256_fmadd_ps(s_blk, vd, acc);
        }
    }

    unsafe { hsum256_ps(acc) }
}

fn dot_q8_0(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx512f` + `fma`).
            return unsafe { dot_q8_0_avx512f(row_bytes, x) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q8_0_avx2_fma(row_bytes, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all `aarch64` targets.
        return unsafe { dot_q8_0_neon(row_bytes, x) };
    }
    #[allow(unreachable_code)]
    dot_q8_0_scalar(row_bytes, x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dot_q8_0_avx512f(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm512_setzero_ps();

    for (blk, xb) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm512_set1_ps(d);
        unsafe {
            let p = blk.as_ptr().add(2);
            let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p as *const __m128i)));
            let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                p.add(16) as *const __m128i
            )));
            let x0 = _mm512_loadu_ps(xb.as_ptr());
            let x1 = _mm512_loadu_ps(xb.as_ptr().add(16));
            let s_blk = _mm512_fmadd_ps(q0, x0, _mm512_mul_ps(q1, x1));
            acc = _mm512_fmadd_ps(s_blk, vd, acc);
        }
    }

    _mm512_reduce_add_ps(acc)
}

pub(crate) fn dot_q8_0_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut j = 0;
        while j < 32 {
            s0 += (qs[j] as i8) as f32 * xb[j];
            s1 += (qs[j + 1] as i8) as f32 * xb[j + 1];
            s2 += (qs[j + 2] as i8) as f32 * xb[j + 2];
            s3 += (qs[j + 3] as i8) as f32 * xb[j + 3];
            j += 4;
        }
        total += ((s0 + s1) + (s2 + s3)) * d;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();

    for (blk, xb) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(d);

        // SAFETY: `blk` is 34 bytes (`[2..34]` is 32 bytes) and `xb` is 32 floats.
        unsafe {
            let qp = blk.as_ptr().add(2);
            let q_lo128 = _mm_loadu_si128(qp as *const __m128i);
            let q_hi128 = _mm_loadu_si128(qp.add(16) as *const __m128i);

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo128));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q_lo128, 8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi128));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q_hi128, 8)));

            let xp = xb.as_ptr();
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            let s01 = _mm256_fmadd_ps(q0, x0, _mm256_mul_ps(q1, x1));
            let s23 = _mm256_fmadd_ps(q2, x2, _mm256_mul_ps(q3, x3));
            let s_blk = _mm256_add_ps(s01, s23);
            acc = _mm256_fmadd_ps(s_blk, vd, acc);
        }
    }

    unsafe { hsum256_ps(acc) }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_q8_0_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = unsafe { vdupq_n_f32(0.0) };

    for (blk, xb) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        unsafe {
            let qp = blk.as_ptr().add(2) as *const i8;
            let q_lo = vld1q_s8(qp);
            let q_hi = vld1q_s8(qp.add(16));

            let lo_0 = vmovl_s8(vget_low_s8(q_lo));
            let lo_1 = vmovl_s8(vget_high_s8(q_lo));
            let hi_0 = vmovl_s8(vget_low_s8(q_hi));
            let hi_1 = vmovl_s8(vget_high_s8(q_hi));

            let xp = xb.as_ptr();
            let mut bsum = vdupq_n_f32(0.0);
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_0))),
                vld1q_f32(xp),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_0))),
                vld1q_f32(xp.add(4)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_1))),
                vld1q_f32(xp.add(8)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_1))),
                vld1q_f32(xp.add(12)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_0))),
                vld1q_f32(xp.add(16)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_0))),
                vld1q_f32(xp.add(20)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_1))),
                vld1q_f32(xp.add(24)),
            );
            bsum = vfmaq_f32(
                bsum,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_1))),
                vld1q_f32(xp.add(28)),
            );

            acc = vfmaq_n_f32(acc, bsum, d);
        }
    }

    unsafe { vaddvq_f32(acc) }
}

fn dot_q4_k(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q4_k_avx2_fma(row_bytes, x) };
        }
    }
    dot_q4_k_scalar(row_bytes, x)
}

pub(crate) fn dot_q4_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xb[chunk * 64..chunk * 64 + 32];
            let x_hi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut qsum1 = 0.0f32;
            let mut xsum1 = 0.0f32;
            let mut qsum2 = 0.0f32;
            let mut xsum2 = 0.0f32;

            for l in 0..32 {
                let byte = q_slice[l];
                let xl = x_lo[l];
                let xh = x_hi[l];
                qsum1 += (byte & 0x0F) as f32 * xl;
                xsum1 += xl;
                qsum2 += (byte >> 4) as f32 * xh;
                xsum2 += xh;
            }
            total += (d1 * qsum1 - min1 * xsum1) + (d2 * qsum2 - min2 * xsum2);
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);

    for (blk, xb) in row_bytes.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let vd1 = _mm256_set1_ps(d * sc1 as f32);
            let vmin1 = _mm256_set1_ps(dmin * m1 as f32);
            let vd2 = _mm256_set1_ps(d * sc2 as f32);
            let vmin2 = _mm256_set1_ps(dmin * m2 as f32);

            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xb[chunk * 64..chunk * 64 + 32];
            let x_hi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            // SAFETY: `q_slice` is 32 bytes, `x_lo` and `x_hi` are each 32 floats.
            unsafe {
                let qp = q_slice.as_ptr();
                let raw_a = _mm_loadu_si128(qp as *const __m128i);
                let raw_b = _mm_loadu_si128(qp.add(16) as *const __m128i);

                // Low nibbles (32 weights) -> dot with `x_lo`
                let lo_a = _mm_and_si128(raw_a, mask_low);
                let lo_b = _mm_and_si128(raw_b, mask_low);
                let ql0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_a));
                let ql1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo_a, 8)));
                let ql2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b));
                let ql3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo_b, 8)));

                let xlp = x_lo.as_ptr();
                let xl0 = _mm256_loadu_ps(xlp);
                let xl1 = _mm256_loadu_ps(xlp.add(8));
                let xl2 = _mm256_loadu_ps(xlp.add(16));
                let xl3 = _mm256_loadu_ps(xlp.add(24));

                let qsum1 = _mm256_add_ps(
                    _mm256_fmadd_ps(ql0, xl0, _mm256_mul_ps(ql1, xl1)),
                    _mm256_fmadd_ps(ql2, xl2, _mm256_mul_ps(ql3, xl3)),
                );
                let xsum1 = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));

                // High nibbles (32 weights) -> dot with `x_hi`
                let hi_a = _mm_and_si128(_mm_srli_epi16(raw_a, 4), mask_low);
                let hi_b = _mm_and_si128(_mm_srli_epi16(raw_b, 4), mask_low);
                let qh0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_a));
                let qh1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi_a, 8)));
                let qh2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b));
                let qh3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi_b, 8)));

                let xhp = x_hi.as_ptr();
                let xh0 = _mm256_loadu_ps(xhp);
                let xh1 = _mm256_loadu_ps(xhp.add(8));
                let xh2 = _mm256_loadu_ps(xhp.add(16));
                let xh3 = _mm256_loadu_ps(xhp.add(24));

                let qsum2 = _mm256_add_ps(
                    _mm256_fmadd_ps(qh0, xh0, _mm256_mul_ps(qh1, xh1)),
                    _mm256_fmadd_ps(qh2, xh2, _mm256_mul_ps(qh3, xh3)),
                );
                let xsum2 = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));

                acc = _mm256_fmadd_ps(qsum1, vd1, acc);
                acc = _mm256_fnmadd_ps(xsum1, vmin1, acc);
                acc = _mm256_fmadd_ps(qsum2, vd2, acc);
                acc = _mm256_fnmadd_ps(xsum2, vmin2, acc);
            }
        }
    }

    unsafe { hsum256_ps(acc) }
}

fn dot_q5_k(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q5_k_avx2_fma(row_bytes, x) };
        }
    }
    dot_q5_k_scalar(row_bytes, x)
}

pub(crate) fn dot_q5_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xb[chunk * 64..chunk * 64 + 32];
            let x_hi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut qsum1 = 0.0f32;
            let mut xsum1 = 0.0f32;
            let mut qsum2 = 0.0f32;
            let mut xsum2 = 0.0f32;

            for l in 0..32 {
                let byte = q_slice[l];
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                let xl = x_lo[l];
                let xh = x_hi[l];
                qsum1 += ((byte & 0x0F) + h1) as f32 * xl;
                xsum1 += xl;
                qsum2 += ((byte >> 4) + h2) as f32 * xh;
                xsum2 += xh;
            }
            total += (d1 * qsum1 - min1 * xsum1) + (d2 * qsum2 - min2 * xsum2);
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_k_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let bit16 = _mm_set1_epi8(0x10);

    for (blk, xb) in row_bytes.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        // SAFETY: `qh` is 32 bytes.
        let (qh_a, qh_b) = unsafe {
            let qhp = qh.as_ptr();
            (
                _mm_loadu_si128(qhp as *const __m128i),
                _mm_loadu_si128(qhp.add(16) as *const __m128i),
            )
        };

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let vd1 = _mm256_set1_ps(d * sc1 as f32);
            let vmin1 = _mm256_set1_ps(dmin * m1 as f32);
            let vd2 = _mm256_set1_ps(d * sc2 as f32);
            let vmin2 = _mm256_set1_ps(dmin * m2 as f32);

            let mask_u1 = _mm_set1_epi8((1u8 << (2 * chunk)) as i8);
            let mask_u2 = _mm_set1_epi8((1u8 << (2 * chunk + 1)) as i8);

            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xb[chunk * 64..chunk * 64 + 32];
            let x_hi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            // SAFETY: `q_slice` is 32 bytes, `x_lo` and `x_hi` are each 32 floats.
            unsafe {
                let qp = q_slice.as_ptr();
                let raw_a = _mm_loadu_si128(qp as *const __m128i);
                let raw_b = _mm_loadu_si128(qp.add(16) as *const __m128i);

                let h1_a = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_a, mask_u1), mask_u1), bit16);
                let h1_b = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_b, mask_u1), mask_u1), bit16);
                let lo_a = _mm_or_si128(_mm_and_si128(raw_a, mask_low), h1_a);
                let lo_b = _mm_or_si128(_mm_and_si128(raw_b, mask_low), h1_b);

                let ql0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_a));
                let ql1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo_a, 8)));
                let ql2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b));
                let ql3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo_b, 8)));

                let xlp = x_lo.as_ptr();
                let xl0 = _mm256_loadu_ps(xlp);
                let xl1 = _mm256_loadu_ps(xlp.add(8));
                let xl2 = _mm256_loadu_ps(xlp.add(16));
                let xl3 = _mm256_loadu_ps(xlp.add(24));

                let qsum1 = _mm256_add_ps(
                    _mm256_fmadd_ps(ql0, xl0, _mm256_mul_ps(ql1, xl1)),
                    _mm256_fmadd_ps(ql2, xl2, _mm256_mul_ps(ql3, xl3)),
                );
                let xsum1 = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));

                let h2_a = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_a, mask_u2), mask_u2), bit16);
                let h2_b = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_b, mask_u2), mask_u2), bit16);
                let hi_a = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw_a, 4), mask_low), h2_a);
                let hi_b = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw_b, 4), mask_low), h2_b);

                let qh0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_a));
                let qh1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi_a, 8)));
                let qh2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b));
                let qh3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi_b, 8)));

                let xhp = x_hi.as_ptr();
                let xh0 = _mm256_loadu_ps(xhp);
                let xh1 = _mm256_loadu_ps(xhp.add(8));
                let xh2 = _mm256_loadu_ps(xhp.add(16));
                let xh3 = _mm256_loadu_ps(xhp.add(24));

                let qsum2 = _mm256_add_ps(
                    _mm256_fmadd_ps(qh0, xh0, _mm256_mul_ps(qh1, xh1)),
                    _mm256_fmadd_ps(qh2, xh2, _mm256_mul_ps(qh3, xh3)),
                );
                let xsum2 = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));

                acc = _mm256_fmadd_ps(qsum1, vd1, acc);
                acc = _mm256_fnmadd_ps(xsum1, vmin1, acc);
                acc = _mm256_fmadd_ps(qsum2, vd2, acc);
                acc = _mm256_fnmadd_ps(xsum2, vmin2, acc);
            }
        }
    }

    unsafe { hsum256_ps(acc) }
}

fn dot_q6_k(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q6_k_avx2_fma(row_bytes, x) };
        }
    }
    dot_q6_k_scalar(row_bytes, x)
}

pub(crate) fn dot_q6_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(210).zip(x.chunks_exact(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..half * 64 + 64];
            let qh_h = &qh[half * 32..half * 32 + 32];
            let sc_h = &scales[half * 8..half * 8 + 8];
            let x_base = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let qh_byte = qh_h[l];
                let q1 = (((ql_h[l] & 0x0F) | ((qh_byte & 3) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_byte >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_byte >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_byte >> 6) & 3) << 4)) as i32) - 32;

                blk_sum += (sc_h[is] as i8) as f32 * q1 as f32 * xb[x_base + l]
                    + (sc_h[is + 2] as i8) as f32 * q2 as f32 * xb[x_base + l + 32]
                    + (sc_h[is + 4] as i8) as f32 * q3 as f32 * xb[x_base + l + 64]
                    + (sc_h[is + 6] as i8) as f32 * q4 as f32 * xb[x_base + l + 96];
            }
        }
        total += d * blk_sum;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_16_i8_f32_avx2(
    q16: x86_intrinsics::__m128i,
    x_ptr: *const f32,
) -> x86_intrinsics::__m256 {
    use x86_intrinsics::*;
    unsafe {
        let q_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
        let q_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q16, 8)));
        let x_lo = _mm256_loadu_ps(x_ptr);
        let x_hi = _mm256_loadu_ps(x_ptr.add(8));
        _mm256_fmadd_ps(q_lo, x_lo, _mm256_mul_ps(q_hi, x_hi))
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q6_k_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low4 = _mm_set1_epi8(0x0F);
    let mask_2bit = _mm_set1_epi8(0x03);
    let minus32 = _mm_set1_epi8(32);

    for (blk, xb) in row_bytes.chunks_exact(210).zip(x.chunks_exact(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

        for half in 0..2 {
            let ql_h = &ql[half * 64..half * 64 + 64];
            let qh_h = &qh[half * 32..half * 32 + 32];
            let sc_h = &scales[half * 8..half * 8 + 8];
            let x_base = half * 128;

            for is in 0..2 {
                let l_off = is * 16;
                let s1 = _mm256_set1_ps(d * (sc_h[is] as i8) as f32);
                let s2 = _mm256_set1_ps(d * (sc_h[is + 2] as i8) as f32);
                let s3 = _mm256_set1_ps(d * (sc_h[is + 4] as i8) as f32);
                let s4 = _mm256_set1_ps(d * (sc_h[is + 6] as i8) as f32);

                // SAFETY: `l_off` is 0 or 16; `ql_h` is 64 bytes, `qh_h` is 32 bytes, `xb` is 256 floats.
                unsafe {
                    let ql0 = _mm_loadu_si128(ql_h.as_ptr().add(l_off) as *const __m128i);
                    let ql1 = _mm_loadu_si128(ql_h.as_ptr().add(l_off + 32) as *const __m128i);
                    let qhv = _mm_loadu_si128(qh_h.as_ptr().add(l_off) as *const __m128i);

                    let q1 = _mm_sub_epi8(
                        _mm_or_si128(
                            _mm_and_si128(ql0, mask_low4),
                            _mm_slli_epi16(_mm_and_si128(qhv, mask_2bit), 4),
                        ),
                        minus32,
                    );
                    let q2 = _mm_sub_epi8(
                        _mm_or_si128(
                            _mm_and_si128(ql1, mask_low4),
                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), mask_2bit), 4),
                        ),
                        minus32,
                    );
                    let q3 = _mm_sub_epi8(
                        _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16(ql0, 4), mask_low4),
                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), mask_2bit), 4),
                        ),
                        minus32,
                    );
                    let q4 = _mm_sub_epi8(
                        _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16(ql1, 4), mask_low4),
                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), mask_2bit), 4),
                        ),
                        minus32,
                    );

                    let xp = xb.as_ptr().add(x_base + l_off);
                    let d1 = dot_16_i8_f32_avx2(q1, xp);
                    let d2 = dot_16_i8_f32_avx2(q2, xp.add(32));
                    let d3 = dot_16_i8_f32_avx2(q3, xp.add(64));
                    let d4 = dot_16_i8_f32_avx2(q4, xp.add(96));

                    acc = _mm256_fmadd_ps(d1, s1, acc);
                    acc = _mm256_fmadd_ps(d2, s2, acc);
                    acc = _mm256_fmadd_ps(d3, s3, acc);
                    acc = _mm256_fmadd_ps(d4, s4, acc);
                }
            }
        }
    }

    unsafe { hsum256_ps(acc) }
}

// ---------------------------------------------------------------------------
// Extended Quantization Kernels: Q5_1, Q8_1, Q2_K, Q3_K, Q8_K, IQ4_NL, IQ4_XS, MXFP4
// ---------------------------------------------------------------------------

/// Non-linear 4-bit lookup table defined by GGML for `IQ4_NL` and `IQ4_XS`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// OCP Microscaling E2M1 4-bit floating-point lookup table for `MXFP4`.
pub const MXFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
fn mxfp4_e8m0_scale(exp_byte: u8) -> f32 {
    if exp_byte == 0 {
        f32::from_bits(1u32 << 22)
    } else if exp_byte == 0xFF {
        0.0
    } else {
        f32::from_bits((exp_byte as u32) << 23)
    }
}

fn dot_f64_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(8).zip(x.iter()) {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(chunk);
        sum += (f64::from_le_bytes(arr) as f32) * xv;
    }
    sum
}

fn dot_i8_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&b, &xv) in row_bytes.iter().zip(x.iter()) {
        sum += ((b as i8) as f32) * xv;
    }
    sum
}

fn dot_i16_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
        sum += (i16::from_le_bytes([chunk[0], chunk[1]]) as f32) * xv;
    }
    sum
}

fn dot_i32_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
        sum += (i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32) * xv;
    }
    sum
}

fn dequantize_q5_1(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(24).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = ((byte & 0x0F) as u32) | xh0;
            let q1 = ((byte >> 4) as u32) | xh1;
            out[j] = d * (q0 as f32) + m;
            out[j + 16] = d * (q1 as f32) + m;
        }
    }
}

fn dot_q5_1(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(24).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let mut qsum = 0.0f32;
        let mut xsum = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = (((byte & 0x0F) as u32) | xh0) as f32;
            let q1 = (((byte >> 4) as u32) | xh1) as f32;
            let x0 = xb[j];
            let x1 = xb[j + 16];
            qsum += q0 * x0 + q1 * x1;
            xsum += x0 + x1;
        }
        total += d * qsum + m * xsum;
    }
    total
}

fn dequantize_q8_1(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(36).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[4..36];
        for j in 0..32 {
            out[j] = (qs[j] as i8) as f32 * d;
        }
    }
}

fn dot_q8_1(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q8_1_avx2_fma(row_bytes, x) };
        }
    }
    dot_q8_1_scalar(row_bytes, x)
}

pub(crate) fn dot_q8_1_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(36).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[4..36];
        let mut s = 0.0f32;
        for j in 0..32 {
            s += (qs[j] as i8) as f32 * xb[j];
        }
        total += s * d;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_1_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    for (blk, xb) in row_bytes.chunks_exact(36).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(d);
        // SAFETY: `blk` is 36 bytes (`[4..36]` is 32 bytes) and `xb` is 32 floats.
        unsafe {
            let qp = blk.as_ptr().add(4);
            let q_lo = _mm_loadu_si128(qp as *const __m128i);
            let q_hi = _mm_loadu_si128(qp.add(16) as *const __m128i);
            let s01 = dot_16_i8_f32_avx2(q_lo, xb.as_ptr());
            let s23 = dot_16_i8_f32_avx2(q_hi, xb.as_ptr().add(16));
            acc = _mm256_fmadd_ps(_mm256_add_ps(s01, s23), vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

fn dequantize_q2_k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(84).zip(dst.chunks_exact_mut(256)) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for step in 0..4 {
                let shift = step * 2;
                let is = n * 8 + step * 2;
                let sc0 = scales[is];
                let dl0 = d * (sc0 & 0x0F) as f32;
                let ml0 = dmin * (sc0 >> 4) as f32;
                let base0 = n * 128 + step * 32;
                for l in 0..16 {
                    out[base0 + l] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                }

                let sc1 = scales[is + 1];
                let dl1 = d * (sc1 & 0x0F) as f32;
                let ml1 = dmin * (sc1 >> 4) as f32;
                for l in 0..16 {
                    out[base0 + 16 + l] = dl1 * ((q[16 + l] >> shift) & 3) as f32 - ml1;
                }
            }
        }
    }
}

fn dot_q2_k(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q2_k_avx2_fma(row_bytes, x) };
        }
    }
    dot_q2_k_scalar(row_bytes, x)
}

pub(crate) fn dot_q2_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(84).zip(x.chunks_exact(256)) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for step in 0..4 {
                let shift = step * 2;
                let is = n * 8 + step * 2;
                let base0 = n * 128 + step * 32;

                let sc0 = scales[is];
                let dl0 = d * (sc0 & 0x0F) as f32;
                let ml0 = dmin * (sc0 >> 4) as f32;
                let mut qsum0 = 0.0f32;
                let mut xsum0 = 0.0f32;
                for l in 0..16 {
                    let xv = xb[base0 + l];
                    qsum0 += ((q[l] >> shift) & 3) as f32 * xv;
                    xsum0 += xv;
                }

                let sc1 = scales[is + 1];
                let dl1 = d * (sc1 & 0x0F) as f32;
                let ml1 = dmin * (sc1 >> 4) as f32;
                let mut qsum1 = 0.0f32;
                let mut xsum1 = 0.0f32;
                for l in 0..16 {
                    let xv = xb[base0 + 16 + l];
                    qsum1 += ((q[16 + l] >> shift) & 3) as f32 * xv;
                    xsum1 += xv;
                }

                total += (dl0 * qsum0 - ml0 * xsum0) + (dl1 * qsum1 - ml1 * xsum1);
            }
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q2_k_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask2 = _mm_set1_epi8(0x03);

    for (blk, xb) in row_bytes.chunks_exact(84).zip(x.chunks_exact(256)) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            unsafe {
                let q0_raw = _mm_loadu_si128(q.as_ptr() as *const __m128i);
                let q1_raw = _mm_loadu_si128(q.as_ptr().add(16) as *const __m128i);

                for step in 0..4 {
                    let shift_v = _mm_cvtsi32_si128((step * 2) as i32);
                    let is = n * 8 + step * 2;
                    let base0 = n * 128 + step * 32;

                    let q0_u8 = _mm_and_si128(_mm_srl_epi16(q0_raw, shift_v), mask2);
                    let q1_u8 = _mm_and_si128(_mm_srl_epi16(q1_raw, shift_v), mask2);

                    let xp0 = xb.as_ptr().add(base0);
                    let x0_a = _mm256_loadu_ps(xp0);
                    let x0_b = _mm256_loadu_ps(xp0.add(8));
                    let q0_a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0_u8));
                    let q0_b =
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(q0_u8, 8)));
                    let qsum0 = _mm256_fmadd_ps(q0_a, x0_a, _mm256_mul_ps(q0_b, x0_b));
                    let xsum0 = _mm256_add_ps(x0_a, x0_b);

                    let sc0 = scales[is];
                    let vdl0 = _mm256_set1_ps(d * (sc0 & 0x0F) as f32);
                    let vml0 = _mm256_set1_ps(dmin * (sc0 >> 4) as f32);
                    acc = _mm256_fmadd_ps(qsum0, vdl0, acc);
                    acc = _mm256_fnmadd_ps(xsum0, vml0, acc);

                    let xp1 = xp0.add(16);
                    let x1_a = _mm256_loadu_ps(xp1);
                    let x1_b = _mm256_loadu_ps(xp1.add(8));
                    let q1_a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_u8));
                    let q1_b =
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128(q1_u8, 8)));
                    let qsum1 = _mm256_fmadd_ps(q1_a, x1_a, _mm256_mul_ps(q1_b, x1_b));
                    let xsum1 = _mm256_add_ps(x1_a, x1_b);

                    let sc1 = scales[is + 1];
                    let vdl1 = _mm256_set1_ps(d * (sc1 & 0x0F) as f32);
                    let vml1 = _mm256_set1_ps(dmin * (sc1 >> 4) as f32);
                    acc = _mm256_fmadd_ps(qsum1, vdl1, acc);
                    acc = _mm256_fnmadd_ps(xsum1, vml1, acc);
                }
            }
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[inline]
fn unpack_q3_k_scales(scales: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let a0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let a1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let t = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);

    let u0 = (a0 & KMASK2) | ((t & KMASK1) << 4);
    let u1 = (a1 & KMASK2) | (((t >> 2) & KMASK1) << 4);
    let u2 = ((a0 >> 4) & KMASK2) | (((t >> 4) & KMASK1) << 4);
    let u3 = ((a1 >> 4) & KMASK2) | (((t >> 6) & KMASK1) << 4);

    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&u0.to_le_bytes());
    raw[4..8].copy_from_slice(&u1.to_le_bytes());
    raw[8..12].copy_from_slice(&u2.to_le_bytes());
    raw[12..16].copy_from_slice(&u3.to_le_bytes());

    let mut out = [0i8; 16];
    for (dst, &b) in out.iter_mut().zip(raw.iter()) {
        *dst = ((b & 0x3F) as i32 - 32) as i8;
    }
    out
}

fn dequantize_q3_k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = unpack_q3_k_scales(&blk[96..108]);
        let d = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for step in 0..4 {
                let shift = step * 2;
                let m = 1u8 << (n * 4 + step);
                let is = n * 8 + step * 2;
                let base0 = n * 128 + step * 32;

                let dl0 = d * (scales[is] as f32);
                for l in 0..16 {
                    let q3 = (((q[l] >> shift) & 3) as i32)
                        - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out[base0 + l] = dl0 * (q3 as f32);
                }

                let dl1 = d * (scales[is + 1] as f32);
                for l in 0..16 {
                    let q3 = (((q[16 + l] >> shift) & 3) as i32)
                        - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    out[base0 + 16 + l] = dl1 * (q3 as f32);
                }
            }
        }
    }
}

fn dot_q3_k(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q3_k_avx2_fma(row_bytes, x) };
        }
    }
    dot_q3_k_scalar(row_bytes, x)
}

pub(crate) fn dot_q3_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(110).zip(x.chunks_exact(256)) {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = unpack_q3_k_scales(&blk[96..108]);
        let d = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for step in 0..4 {
                let shift = step * 2;
                let m = 1u8 << (n * 4 + step);
                let is = n * 8 + step * 2;
                let base0 = n * 128 + step * 32;

                let dl0 = d * (scales[is] as f32);
                let mut s0 = 0.0f32;
                for l in 0..16 {
                    let q3 = (((q[l] >> shift) & 3) as i32)
                        - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    s0 += (q3 as f32) * xb[base0 + l];
                }

                let dl1 = d * (scales[is + 1] as f32);
                let mut s1 = 0.0f32;
                for l in 0..16 {
                    let q3 = (((q[16 + l] >> shift) & 3) as i32)
                        - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    s1 += (q3 as f32) * xb[base0 + 16 + l];
                }

                total += dl0 * s0 + dl1 * s1;
            }
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q3_k_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask2 = _mm_set1_epi8(0x03);
    let zero128 = _mm_setzero_si128();
    let four128 = _mm_set1_epi8(4);

    for (blk, xb) in row_bytes.chunks_exact(110).zip(x.chunks_exact(256)) {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = unpack_q3_k_scales(&blk[96..108]);
        let d = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

        unsafe {
            let hm0 = _mm_loadu_si128(hmask.as_ptr() as *const __m128i);
            let hm1 = _mm_loadu_si128(hmask.as_ptr().add(16) as *const __m128i);

            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                let q0_raw = _mm_loadu_si128(q.as_ptr() as *const __m128i);
                let q1_raw = _mm_loadu_si128(q.as_ptr().add(16) as *const __m128i);

                for step in 0..4 {
                    let shift_v = _mm_cvtsi32_si128((step * 2) as i32);
                    let vm = _mm_set1_epi8((1u8 << (n * 4 + step)) as i8);
                    let is = n * 8 + step * 2;
                    let base0 = n * 128 + step * 32;

                    // If `(hmask & m) == 0`, `_mm_cmpeq_epi8` is `0xFF`, so `& 4` yields `4`, else `0`.
                    let sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm0, vm), zero128), four128);
                    let sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm1, vm), zero128), four128);

                    let q0_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srl_epi16(q0_raw, shift_v), mask2), sub0);
                    let q1_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srl_epi16(q1_raw, shift_v), mask2), sub1);

                    let xp = xb.as_ptr().add(base0);
                    let s0 = dot_16_i8_f32_avx2(q0_i8, xp);
                    let s1 = dot_16_i8_f32_avx2(q1_i8, xp.add(16));

                    acc = _mm256_fmadd_ps(s0, _mm256_set1_ps(d * (scales[is] as f32)), acc);
                    acc = _mm256_fmadd_ps(s1, _mm256_set1_ps(d * (scales[is + 1] as f32)), acc);
                }
            }
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[allow(non_snake_case)]
fn dequantize_q8_K(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(292).zip(dst.chunks_exact_mut(256)) {
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let qs = &blk[4..260];
        for i in 0..256 {
            out[i] = d * ((qs[i] as i8) as f32);
        }
    }
}

fn dot_q8_k(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_q8_k_avx2_fma(row_bytes, x) };
        }
    }
    dot_q8_k_scalar(row_bytes, x)
}

pub(crate) fn dot_q8_k_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(292).zip(x.chunks_exact(256)) {
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let qs = &blk[4..260];
        let mut s = 0.0f32;
        for i in 0..256 {
            s += ((qs[i] as i8) as f32) * xb[i];
        }
        total += d * s;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_k_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    for (blk, xb) in row_bytes.chunks_exact(292).zip(x.chunks_exact(256)) {
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let vd = _mm256_set1_ps(d);
        let mut blk_sum = _mm256_setzero_ps();
        // SAFETY: `blk[4..260]` is 256 bytes (16 chunks of 16 bytes) and `xb` is 256 floats.
        unsafe {
            let qp = blk.as_ptr().add(4);
            let xp = xb.as_ptr();
            for chunk in 0..16 {
                let q16 = _mm_loadu_si128(qp.add(chunk * 16) as *const __m128i);
                let s = dot_16_i8_f32_avx2(q16, xp.add(chunk * 16));
                blk_sum = _mm256_add_ps(blk_sum, s);
            }
            acc = _mm256_fmadd_ps(blk_sum, vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

fn dequantize_iq4_nl(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            let byte = qs[j];
            out[j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
            out[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
        }
    }
}

fn dot_iq4_nl(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_iq4_nl_avx2_fma(row_bytes, x) };
        }
    }
    dot_iq4_nl_scalar(row_bytes, x)
}

pub(crate) fn dot_iq4_nl_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            s0 += (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32) * xb[j];
            s1 += (KVALUES_IQ4NL[(byte >> 4) as usize] as f32) * xb[j + 16];
        }
        total += (s0 + s1) * d;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq4_nl_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    // Load the 16-byte IQ4_NL lookup table into a 128-bit register for hardware `_mm_shuffle_epi8` (`pshufb`)!
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };

    for (blk, xb) in row_bytes.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(d);
        // SAFETY: `blk` is 18 bytes (`[2..18]` is 16 bytes) and `xb` is 32 floats.
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo_idx = _mm_and_si128(raw128, mask_low);
            let hi_idx = _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low);
            let lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
            let hi_i8 = _mm_shuffle_epi8(lut, hi_idx);

            let s01 = dot_16_i8_f32_avx2(lo_i8, xb.as_ptr());
            let s23 = dot_16_i8_f32_avx2(hi_i8, xb.as_ptr().add(16));
            acc = _mm256_fmadd_ps(_mm256_add_ps(s01, s23), vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

fn dequantize_iq4_xs(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(136).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl = d * ((ls as i32 - 32) as f32);
            let q_sub = &qs[ib * 16..ib * 16 + 16];
            let base = ib * 32;
            for j in 0..16 {
                let byte = q_sub[j];
                out[base + j] = dl * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                out[base + j + 16] = dl * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
            }
        }
    }
}

fn dot_iq4_xs(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_iq4_xs_avx2_fma(row_bytes, x) };
        }
    }
    dot_iq4_xs_scalar(row_bytes, x)
}

pub(crate) fn dot_iq4_xs_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(136).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl = d * ((ls as i32 - 32) as f32);
            let q_sub = &qs[ib * 16..ib * 16 + 16];
            let base = ib * 32;
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for j in 0..16 {
                let byte = q_sub[j];
                s0 += (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32) * xb[base + j];
                s1 += (KVALUES_IQ4NL[(byte >> 4) as usize] as f32) * xb[base + j + 16];
            }
            total += dl * (s0 + s1);
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq4_xs_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };

    for (blk, xb) in row_bytes.chunks_exact(136).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let vdl = _mm256_set1_ps(d * ((ls as i32 - 32) as f32));
            unsafe {
                let raw128 = _mm_loadu_si128(qs.as_ptr().add(ib * 16) as *const __m128i);
                let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw128, mask_low));
                let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low));
                let xp = xb.as_ptr().add(ib * 32);
                let s01 = dot_16_i8_f32_avx2(lo_i8, xp);
                let s23 = dot_16_i8_f32_avx2(hi_i8, xp.add(16));
                acc = _mm256_fmadd_ps(_mm256_add_ps(s01, s23), vdl, acc);
            }
        }
    }
    unsafe { hsum256_ps(acc) }
}

fn dequantize_mxfp4(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(17).zip(dst.chunks_exact_mut(32)) {
        let d = mxfp4_e8m0_scale(blk[0]);
        let qs = &blk[1..17];
        for j in 0..16 {
            let byte = qs[j];
            out[j] = d * MXFP4_E2M1_LUT[(byte & 0x0F) as usize];
            out[j + 16] = d * MXFP4_E2M1_LUT[(byte >> 4) as usize];
        }
    }
}

/// Exact integer x2 lookup table for `MXFP4` E2M1 (`2 * MXFP4_E2M1_LUT`), enabling hardware
/// `_mm_shuffle_epi8` (`pshufb`) 16-way parallel lookup in AVX2!
const MXFP4_I8_X2_LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

fn dot_mxfp4(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_mxfp4_avx2_fma(row_bytes, x) };
        }
    }
    dot_mxfp4_scalar(row_bytes, x)
}

pub(crate) fn dot_mxfp4_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(17).zip(x.chunks_exact(32)) {
        let d = mxfp4_e8m0_scale(blk[0]);
        let qs = &blk[1..17];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            s0 += MXFP4_E2M1_LUT[(byte & 0x0F) as usize] * xb[j];
            s1 += MXFP4_E2M1_LUT[(byte >> 4) as usize] * xb[j + 16];
        }
        total += d * (s0 + s1);
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_mxfp4_avx2_fma(row_bytes: &[u8], x: &[f32]) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let lut = unsafe { _mm_loadu_si128(MXFP4_I8_X2_LUT.as_ptr() as *const __m128i) };

    for (blk, xb) in row_bytes.chunks_exact(17).zip(x.chunks_exact(32)) {
        // Divide scale by 2.0 because `MXFP4_I8_X2_LUT` stores `2 * E2M1`.
        let d_half = mxfp4_e8m0_scale(blk[0]) * 0.5;
        let vd = _mm256_set1_ps(d_half);
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(1) as *const __m128i);
            let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw128, mask_low));
            let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low));
            let s01 = dot_16_i8_f32_avx2(lo_i8, xb.as_ptr());
            let s23 = dot_16_i8_f32_avx2(hi_i8, xb.as_ptr().add(16));
            acc = _mm256_fmadd_ps(_mm256_add_ps(s01, s23), vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

// ---------------------------------------------------------------------------
// Hardware Integer SIMD Dot-Product (`Q8_0` Activation across GGML Quant Formats)
// ---------------------------------------------------------------------------

/// Pre-quantized `Q8_0` activation vector enabling hardware integer SIMD (`_mm256_maddubs_epi16` /
/// `_mm_maddubs_epi16`) matrix-vector and batched prefill dot products across all major quant formats.
#[derive(Debug, Clone)]
pub struct QuantizedActivationQ8 {
    pub scales: Vec<f32>,
    pub bsums16: Vec<f32>,
    pub bsums32: Vec<f32>,
    pub qs: Vec<i8>,
}

impl QuantizedActivationQ8 {
    /// Returns `true` when `weight_type` and row width `n_cols` support `Q8_0` integer SIMD activation.
    #[inline]
    pub const fn supports_q8_activated(weight_type: GgmlType, n_cols: usize) -> bool {
        if n_cols == 0 {
            return false;
        }
        match weight_type {
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => {
                n_cols % 256 == 0
            }
            GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::IQ4_NL
            | GgmlType::MXFP4 => n_cols % 32 == 0,
            _ => false,
        }
    }

    /// Quantizes `x` (length must be a multiple of 32) into 32-element `i8` blocks + `f32` scales
    /// plus precomputed 16/32-element scaled activation sums for zero-overhead K-quant bias folding.
    pub fn from_f32_slice(x: &[f32]) -> Result<Self> {
        if x.is_empty() || x.len() % 32 != 0 {
            return Err(ComputeError::DimensionMismatch {
                context: "QuantizedActivationQ8::from_f32_slice (must be multiple of 32)",
                expected: 32,
                actual: x.len(),
            });
        }
        let n_blocks = x.len() / 32;
        let mut scales = Vec::with_capacity(n_blocks);
        let mut bsums16 = Vec::with_capacity(n_blocks * 2);
        let mut bsums32 = Vec::with_capacity(n_blocks);
        let mut qs = vec![0i8; x.len()];

        for (blk_f32, blk_q) in x.chunks_exact(32).zip(qs.chunks_exact_mut(32)) {
            let mut amax = 0.0f32;
            for &v in blk_f32 {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            scales.push(d);
            let mut sum_lo = 0i32;
            let mut sum_hi = 0i32;
            for (j, &v) in blk_f32.iter().enumerate() {
                let qi = (v * id).round().clamp(-127.0, 127.0) as i8;
                blk_q[j] = qi;
                if j < 16 {
                    sum_lo += qi as i32;
                } else {
                    sum_hi += qi as i32;
                }
            }
            let b0 = d * (sum_lo as f32);
            let b1 = d * (sum_hi as f32);
            bsums16.push(b0);
            bsums16.push(b1);
            bsums32.push(b0 + b1);
        }

        Ok(Self {
            scales,
            bsums16,
            bsums32,
            qs,
        })
    }
}

/// Computes `dot(W_row, x_q8)` using hardware AVX2 or SSSE3 integer dot-product instructions
/// (`vpmaddubsw` / `pmaddubsw`) across `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`,
/// `IQ4_NL`, `IQ4_XS`, and `MXFP4`.
pub fn vec_dot_q8_activated(
    row_bytes: &[u8],
    weight_type: GgmlType,
    x_q8: &QuantizedActivationQ8,
) -> Result<f32> {
    if !QuantizedActivationQ8::supports_q8_activated(weight_type, x_q8.qs.len()) {
        return Err(ComputeError::UnsupportedQuantType(weight_type));
    }
    let expected = row_byte_size(weight_type, x_q8.qs.len())?;
    if row_bytes.len() != expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "vec_dot_q8_activated",
            expected,
            actual: row_bytes.len(),
        });
    }
    Ok(vec_dot_q8_activated_unchecked(row_bytes, weight_type, x_q8))
}

#[inline]
pub(crate) fn vec_dot_q8_activated_unchecked(
    row_bytes: &[u8],
    weight_type: GgmlType,
    x_q8: &QuantizedActivationQ8,
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if weight_type == GgmlType::IQ4_XS
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_iq4_xs_q8_avx512(row_bytes, x_q8) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                match weight_type {
                    GgmlType::Q8_0 => return dot_q8_0_q8_avx2(row_bytes, x_q8),
                    GgmlType::Q4_0 => return dot_q4_0_q8_avx2(row_bytes, x_q8),
                    GgmlType::Q5_0 => return dot_q5_0_q8_avx2(row_bytes, x_q8),
                    GgmlType::Q4_K => return dot_q4_k_q8_avx2(row_bytes, x_q8),
                    GgmlType::Q5_K => return dot_q5_k_q8_avx2(row_bytes, x_q8),
                    GgmlType::Q6_K => return dot_q6_k_q8_avx2(row_bytes, x_q8),
                    GgmlType::IQ4_NL => return dot_iq4_nl_q8_avx2(row_bytes, x_q8),
                    GgmlType::IQ4_XS => return dot_iq4_xs_q8_avx2(row_bytes, x_q8),
                    GgmlType::MXFP4 => return dot_mxfp4_q8_avx2(row_bytes, x_q8),
                    _ => {}
                }
            }
        }
        if std::is_x86_feature_detected!("ssse3") {
            unsafe {
                match weight_type {
                    GgmlType::Q8_0 => return dot_q8_0_q8_ssse3(row_bytes, x_q8),
                    GgmlType::Q4_0 => return dot_q4_0_q8_ssse3(row_bytes, x_q8),
                    GgmlType::Q4_K => return dot_q4_k_q8_ssse3(row_bytes, x_q8),
                    GgmlType::Q6_K => return dot_q6_k_q8_ssse3(row_bytes, x_q8),
                    GgmlType::IQ4_XS => return dot_iq4_xs_q8_ssse3(row_bytes, x_q8),
                    _ => {}
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if weight_type == GgmlType::IQ4_XS {
            return unsafe { dot_iq4_xs_q8_neon(row_bytes, x_q8) };
        }
    }

    match weight_type {
        GgmlType::Q8_0 => dot_q8_0_q8_scalar(row_bytes, x_q8),
        GgmlType::Q4_0 => dot_q4_0_q8_scalar(row_bytes, x_q8),
        GgmlType::Q5_0 => dot_q5_0_q8_scalar(row_bytes, x_q8),
        GgmlType::Q4_K => dot_q4_k_q8_scalar(row_bytes, x_q8),
        GgmlType::Q5_K => dot_q5_k_q8_scalar(row_bytes, x_q8),
        GgmlType::Q6_K => dot_q6_k_q8_scalar(row_bytes, x_q8),
        GgmlType::IQ4_NL => dot_iq4_nl_q8_scalar(row_bytes, x_q8),
        GgmlType::IQ4_XS => dot_iq4_xs_q8_scalar(row_bytes, x_q8),
        GgmlType::MXFP4 => dot_mxfp4_q8_scalar(row_bytes, x_q8),
        _ => 0.0,
    }
}

pub(crate) fn dot_q8_0_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(34)
        .zip(x_q8.qs.chunks_exact(32))
        .enumerate()
    {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let d = dw * x_q8.scales[b];
        let mut isum = 0i32;
        for j in 0..32 {
            isum += (blk[2 + j] as i8 as i32) * (xq[j] as i32);
        }
        total += (isum as f32) * d;
    }
    total
}

pub(crate) fn dot_q4_0_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(18)
        .zip(x_q8.qs.chunks_exact(32))
        .enumerate()
    {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let d = dw * x_q8.scales[b];
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            isum += lo * (xq[j] as i32) + hi * (xq[j + 16] as i32);
        }
        total += (isum as f32) * d;
    }
    total
}

pub(crate) fn dot_q5_0_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(22)
        .zip(x_q8.qs.chunks_exact(32))
        .enumerate()
    {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = qs[j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = ((byte & 0x0F) as u32 | xh0) as i32;
            let q1 = ((byte >> 4) as u32 | xh1) as i32;
            isum += q0 * (xq[j] as i32) + q1 * (xq[j + 16] as i32);
        }
        total += dw * (x_q8.scales[b] * (isum as f32) - 16.0 * x_q8.bsums32[b]);
    }
    total
}

pub(crate) fn dot_q4_k_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(144)
        .zip(x_q8.qs.chunks_exact(256))
        .enumerate()
    {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let sb_base = b * 8;

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xq[chunk * 64..chunk * 64 + 32];
            let x_hi = &xq[chunk * 64 + 32..chunk * 64 + 64];

            let mut isum1 = 0i32;
            let mut isum2 = 0i32;
            for l in 0..32 {
                let byte = q_slice[l];
                isum1 += (byte & 0x0F) as i32 * (x_lo[l] as i32);
                isum2 += (byte >> 4) as i32 * (x_hi[l] as i32);
            }
            let s1 = sb_base + is;
            let s2 = sb_base + is + 1;
            total += (d * (sc1 as f32) * x_q8.scales[s1] * (isum1 as f32)
                - dmin * (m1 as f32) * x_q8.bsums32[s1])
                + (d * (sc2 as f32) * x_q8.scales[s2] * (isum2 as f32)
                    - dmin * (m2 as f32) * x_q8.bsums32[s2]);
        }
    }
    total
}

pub(crate) fn dot_q5_k_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(176)
        .zip(x_q8.qs.chunks_exact(256))
        .enumerate()
    {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let sb_base = b * 8;

        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xq[chunk * 64..chunk * 64 + 32];
            let x_hi = &xq[chunk * 64 + 32..chunk * 64 + 64];

            let mut isum1 = 0i32;
            let mut isum2 = 0i32;
            for l in 0..32 {
                let byte = q_slice[l];
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                isum1 += ((byte & 0x0F) + h1) as i32 * (x_lo[l] as i32);
                isum2 += ((byte >> 4) + h2) as i32 * (x_hi[l] as i32);
            }
            let s1 = sb_base + is;
            let s2 = sb_base + is + 1;
            total += (d * (sc1 as f32) * x_q8.scales[s1] * (isum1 as f32)
                - dmin * (m1 as f32) * x_q8.bsums32[s1])
                + (d * (sc2 as f32) * x_q8.scales[s2] * (isum2 as f32)
                    - dmin * (m2 as f32) * x_q8.bsums32[s2]);
        }
    }
    total
}

pub(crate) fn dot_q6_k_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(210)
        .zip(x_q8.qs.chunks_exact(256))
        .enumerate()
    {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let blk32_base = b * 8;
        let sub16_base = b * 16;

        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..half * 64 + 64];
            let qh_h = &qh[half * 32..half * 32 + 32];
            let sc_h = &scales[half * 8..half * 8 + 8];
            let x_h = &xq[half * 128..half * 128 + 128];
            let sb32 = blk32_base + half * 4;
            let sb16 = sub16_base + half * 8;

            for is in 0..2 {
                let off = is * 16;
                let mut i1 = 0i32;
                let mut i2 = 0i32;
                let mut i3 = 0i32;
                let mut i4 = 0i32;
                for l in off..(off + 16) {
                    let qh_b = qh_h[l];
                    let q1 = ((ql_h[l] & 0x0F) | ((qh_b & 3) << 4)) as i32;
                    let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32;
                    let q3 = ((ql_h[l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                    let q4 = ((ql_h[l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;
                    i1 += q1 * (x_h[l] as i32);
                    i2 += q2 * (x_h[l + 32] as i32);
                    i3 += q3 * (x_h[l + 64] as i32);
                    i4 += q4 * (x_h[l + 96] as i32);
                }
                let s1 = (sc_h[is] as i8) as f32;
                let s2 = (sc_h[is + 2] as i8) as f32;
                let s3 = (sc_h[is + 4] as i8) as f32;
                let s4 = (sc_h[is + 6] as i8) as f32;
                blk_sum += s1 * (x_q8.scales[sb32] * (i1 as f32) - 32.0 * x_q8.bsums16[sb16 + is]);
                blk_sum += s2 * (x_q8.scales[sb32 + 1] * (i2 as f32) - 32.0 * x_q8.bsums16[sb16 + 2 + is]);
                blk_sum += s3 * (x_q8.scales[sb32 + 2] * (i3 as f32) - 32.0 * x_q8.bsums16[sb16 + 4 + is]);
                blk_sum += s4 * (x_q8.scales[sb32 + 3] * (i4 as f32) - 32.0 * x_q8.bsums16[sb16 + 6 + is]);
            }
        }
        total += d * blk_sum;
    }
    total
}

pub(crate) fn dot_iq4_nl_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(18)
        .zip(x_q8.qs.chunks_exact(32))
        .enumerate()
    {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let d = dw * x_q8.scales[b];
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let lo = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
            let hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
            isum += lo * (xq[j] as i32) + hi * (xq[j + 16] as i32);
        }
        total += (isum as f32) * d;
    }
    total
}

pub(crate) fn dot_iq4_xs_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(136)
        .zip(x_q8.qs.chunks_exact(256))
        .enumerate()
    {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let sb_base = b * 8;

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl = d * ((ls as i32 - 32) as f32) * x_q8.scales[sb_base + ib];
            let q_sub = &qs[ib * 16..ib * 16 + 16];
            let x_sub = &xq[ib * 32..ib * 32 + 32];
            let mut isum = 0i32;
            for j in 0..16 {
                let byte = q_sub[j];
                let lo = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
                let hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                isum += lo * (x_sub[j] as i32) + hi * (x_sub[j + 16] as i32);
            }
            total += dl * (isum as f32);
        }
    }
    total
}

pub(crate) fn dot_mxfp4_q8_scalar(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    let mut total = 0.0f32;
    for (b, (blk, xq)) in row_bytes
        .chunks_exact(17)
        .zip(x_q8.qs.chunks_exact(32))
        .enumerate()
    {
        let d_half = mxfp4_e8m0_scale(blk[0]) * 0.5 * x_q8.scales[b];
        let qs = &blk[1..17];
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = qs[j];
            let lo = MXFP4_I8_X2_LUT[(byte & 0x0F) as usize] as i32;
            let hi = MXFP4_I8_X2_LUT[(byte >> 4) as usize] as i32;
            isum += lo * (xq[j] as i32) + hi * (xq[j + 16] as i32);
        }
        total += d_half * (isum as f32);
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn madd_i8x32_avx2(
    qw: x86_intrinsics::__m256i,
    qx: x86_intrinsics::__m256i,
) -> x86_intrinsics::__m256 {
    use x86_intrinsics::*;
    let ones16 = _mm256_set1_epi16(1);
    let ax = _mm256_sign_epi8(qw, qw);
    let sy = _mm256_sign_epi8(qx, qw);
    let prod16 = _mm256_maddubs_epi16(ax, sy);
    let prod32 = _mm256_madd_epi16(prod16, ones16);
    _mm256_cvtepi32_ps(prod32)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn madd_u8_i8x32_avx2(
    uw: x86_intrinsics::__m256i,
    qx: x86_intrinsics::__m256i,
) -> x86_intrinsics::__m256 {
    use x86_intrinsics::*;
    let ones16 = _mm256_set1_epi16(1);
    let prod16 = _mm256_maddubs_epi16(uw, qx);
    let prod32 = _mm256_madd_epi16(prod16, ones16);
    _mm256_cvtepi32_ps(prod32)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(34).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(dw * x_q8.scales[b]);
        unsafe {
            let qw = _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i);
            let qx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
            let sum_f32 = madd_i8x32_avx2(qw, qx);
            acc = _mm256_fmadd_ps(sum_f32, vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let minus8 = _mm_set1_epi8(8);
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(18).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(dw * x_q8.scales[b]);
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo128 = _mm_sub_epi8(_mm_and_si128(raw128, mask_low), minus8);
            let hi128 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low), minus8);
            let qw = _mm256_set_m128i(hi128, lo128);
            let qx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
            let sum_f32 = madd_i8x32_avx2(qw, qx);
            acc = _mm256_fmadd_ps(sum_f32, vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_0_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let mask_low = _mm_set1_epi8(0x0F);
    let bit16 = _mm_set1_epi8(0x10);
    let bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(22).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        bias_sum -= 16.0 * dw * x_q8.bsums32[b];
        let vd = _mm256_set1_ps(dw * x_q8.scales[b]);
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(6) as *const __m128i);
            let qh_lo = _mm_unpacklo_epi64(
                _mm_set1_epi8(blk[2] as i8),
                _mm_set1_epi8(blk[3] as i8),
            );
            let qh_hi = _mm_unpacklo_epi64(
                _mm_set1_epi8(blk[4] as i8),
                _mm_set1_epi8(blk[5] as i8),
            );
            let h_lo = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_lo, bit_mask), bit_mask),
                bit16,
            );
            let h_hi = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_and_si128(qh_hi, bit_mask), bit_mask),
                bit16,
            );
            let lo128 = _mm_or_si128(_mm_and_si128(raw128, mask_low), h_lo);
            let hi128 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low), h_hi);
            let uw = _mm256_set_m128i(hi128, lo128);
            let qx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
            let sum_f32 = madd_u8_i8x32_avx2(uw, qx);
            acc = _mm256_fmadd_ps(sum_f32, vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) + bias_sum }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let mask_low = _mm256_set1_epi8(0x0F);
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(144).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let sb_base = b * 8;

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let s1 = sb_base + is;
            let s2 = sb_base + is + 1;
            bias_sum -= dmin * (m1 as f32) * x_q8.bsums32[s1] + dmin * (m2 as f32) * x_q8.bsums32[s2];

            let vd1 = _mm256_set1_ps(d * (sc1 as f32) * x_q8.scales[s1]);
            let vd2 = _mm256_set1_ps(d * (sc2 as f32) * x_q8.scales[s2]);

            unsafe {
                let raw256 = _mm256_loadu_si256(qs.as_ptr().add(chunk * 32) as *const __m256i);
                let uw_lo = _mm256_and_si256(raw256, mask_low);
                let uw_hi = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), mask_low);
                let x_lo = _mm256_loadu_si256(x_ptr.add(s1 * 32) as *const __m256i);
                let x_hi = _mm256_loadu_si256(x_ptr.add(s2 * 32) as *const __m256i);
                acc = _mm256_fmadd_ps(madd_u8_i8x32_avx2(uw_lo, x_lo), vd1, acc);
                acc = _mm256_fmadd_ps(madd_u8_i8x32_avx2(uw_hi, x_hi), vd2, acc);
            }
        }
    }
    unsafe { hsum256_ps(acc) + bias_sum }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_k_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let mask_low = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(0x10);
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(176).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh256 = unsafe { _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i) };
        let qs = &blk[48..176];
        let sb_base = b * 8;

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let s1 = sb_base + is;
            let s2 = sb_base + is + 1;
            bias_sum -= dmin * (m1 as f32) * x_q8.bsums32[s1] + dmin * (m2 as f32) * x_q8.bsums32[s2];

            let vd1 = _mm256_set1_ps(d * (sc1 as f32) * x_q8.scales[s1]);
            let vd2 = _mm256_set1_ps(d * (sc2 as f32) * x_q8.scales[s2]);
            let mask_u1 = _mm256_set1_epi8((1u8 << (2 * chunk)) as i8);
            let mask_u2 = _mm256_set1_epi8((1u8 << (2 * chunk + 1)) as i8);

            unsafe {
                let raw256 = _mm256_loadu_si256(qs.as_ptr().add(chunk * 32) as *const __m256i);
                let h1 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh256, mask_u1), mask_u1),
                    bit16,
                );
                let h2 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh256, mask_u2), mask_u2),
                    bit16,
                );
                let uw_lo = _mm256_or_si256(_mm256_and_si256(raw256, mask_low), h1);
                let uw_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw256, 4), mask_low), h2);
                let x_lo = _mm256_loadu_si256(x_ptr.add(s1 * 32) as *const __m256i);
                let x_hi = _mm256_loadu_si256(x_ptr.add(s2 * 32) as *const __m256i);
                acc = _mm256_fmadd_ps(madd_u8_i8x32_avx2(uw_lo, x_lo), vd1, acc);
                acc = _mm256_fmadd_ps(madd_u8_i8x32_avx2(uw_hi, x_hi), vd2, acc);
            }
        }
    }
    unsafe { hsum256_ps(acc) + bias_sum }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q6_k_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mut bias_sum = 0.0f32;
    let mask_low = _mm256_set1_epi8(0x0F);
    let mask_qh0 = _mm256_set1_epi8(0x03);
    let mask_qh1 = _mm256_set1_epi8(0x0C);
    let mask_qh2 = _mm256_set1_epi8(0x30);
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let blk32_base = b * 8;
        let sub16_base = b * 16;

        for half in 0..2 {
            let sc_h = &scales[half * 8..half * 8 + 8];
            let sb32 = blk32_base + half * 4;
            let sb16 = sub16_base + half * 8;

            unsafe {
                let ql_p = ql.as_ptr().add(half * 64);
                let ql0 = _mm256_loadu_si256(ql_p as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_p.add(32) as *const __m256i);
                let qh256 = _mm256_loadu_si256(qh.as_ptr().add(half * 32) as *const __m256i);

                let uw1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_low),
                    _mm256_slli_epi16(_mm256_and_si256(qh256, mask_qh0), 4),
                );
                let uw2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_low),
                    _mm256_slli_epi16(_mm256_and_si256(qh256, mask_qh1), 2),
                );
                let uw3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_low),
                    _mm256_and_si256(qh256, mask_qh2),
                );
                let uw4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_low),
                    _mm256_and_si256(_mm256_srli_epi16(qh256, 2), mask_qh2),
                );

                let uws = [uw1, uw2, uw3, uw4];
                for q in 0..4 {
                    let s0 = (sc_h[q * 2] as i8) as f32;
                    let s1 = (sc_h[q * 2 + 1] as i8) as f32;
                    let dx = x_q8.scales[sb32 + q];
                    bias_sum -= 32.0 * d * (s0 * x_q8.bsums16[sb16 + q * 2] + s1 * x_q8.bsums16[sb16 + q * 2 + 1]);
                    let vscale = _mm256_set_m128(_mm_set1_ps(d * s1 * dx), _mm_set1_ps(d * s0 * dx));
                    let xq = _mm256_loadu_si256(x_ptr.add((sb32 + q) * 32) as *const __m256i);
                    acc = _mm256_fmadd_ps(madd_u8_i8x32_avx2(uws[q], xq), vscale, acc);
                }
            }
        }
    }
    unsafe { hsum256_ps(acc) + bias_sum }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq4_nl_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(18).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let vd = _mm256_set1_ps(dw * x_q8.scales[b]);
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo128 = _mm_shuffle_epi8(lut, _mm_and_si128(raw128, mask_low));
            let hi128 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low));
            let qw = _mm256_set_m128i(hi128, lo128);
            let qx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
            let sum_f32 = madd_i8x32_avx2(qw, qx);
            acc = _mm256_fmadd_ps(sum_f32, vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_iq4_xs_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(136).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let sb_base = b * 8;

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for (pair, &sl) in scales_l.iter().enumerate() {
            let ib0 = pair * 2;
            let ib1 = ib0 + 1;
            let ls0 = ((sl & 0x0F) | ((((scales_h >> (2 * ib0)) & 3) as u8) << 4)) as i32 - 32;
            let ls1 = ((sl >> 4) | ((((scales_h >> (2 * ib1)) & 3) as u8) << 4)) as i32 - 32;
            let vd0 = _mm256_set1_ps((ls0 as f32) * x_q8.scales[sb_base + ib0]);
            let vd1 = _mm256_set1_ps((ls1 as f32) * x_q8.scales[sb_base + ib1]);
            unsafe {
                let raw0 = _mm_loadu_si128(qs.as_ptr().add(ib0 * 16) as *const __m128i);
                let qw0 = _mm256_set_m128i(
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_low)),
                    _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask_low)),
                );
                let qx0 = _mm256_loadu_si256(x_ptr.add((sb_base + ib0) * 32) as *const __m256i);
                acc0 = _mm256_fmadd_ps(madd_i8x32_avx2(qw0, qx0), vd0, acc0);

                let raw1 = _mm_loadu_si128(qs.as_ptr().add(ib1 * 16) as *const __m128i);
                let qw1 = _mm256_set_m128i(
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_low)),
                    _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask_low)),
                );
                let qx1 = _mm256_loadu_si256(x_ptr.add((sb_base + ib1) * 32) as *const __m256i);
                acc1 = _mm256_fmadd_ps(madd_i8x32_avx2(qw1, qx1), vd1, acc1);
            }
        }
        let vd = _mm256_set1_ps(d);
        total = _mm256_fmadd_ps(_mm256_add_ps(acc0, acc1), vd, total);
    }
    unsafe { hsum256_ps(total) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "fma")]
unsafe fn dot_iq4_xs_q8_avx512(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = _mm512_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let ones16 = _mm512_set1_epi16(1);
    let zero512 = _mm512_setzero_si512();
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(136).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let sb_base = b * 8;
        let mut blk_acc = _mm512_setzero_ps();

        for (pair, &sl) in scales_l.iter().enumerate() {
            let ib0 = pair * 2;
            let ib1 = ib0 + 1;
            let ls0 = ((sl & 0x0F) | ((((scales_h >> (2 * ib0)) & 3) as u8) << 4)) as i32 - 32;
            let ls1 = ((sl >> 4) | ((((scales_h >> (2 * ib1)) & 3) as u8) << 4)) as i32 - 32;
            let s0 = (ls0 as f32) * x_q8.scales[sb_base + ib0];
            let s1 = (ls1 as f32) * x_q8.scales[sb_base + ib1];
            unsafe {
                let vscale = _mm512_castsi512_ps(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_castps_si256(_mm256_set1_ps(s0))),
                    _mm256_castps_si256(_mm256_set1_ps(s1)),
                    1,
                ));
                let raw0 = _mm_loadu_si128(qs.as_ptr().add(ib0 * 16) as *const __m128i);
                let qw0 = _mm256_set_m128i(
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_low)),
                    _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask_low)),
                );
                let raw1 = _mm_loadu_si128(qs.as_ptr().add(ib1 * 16) as *const __m128i);
                let qw1 = _mm256_set_m128i(
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_low)),
                    _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask_low)),
                );
                let qw512 = _mm512_inserti64x4(_mm512_castsi256_si512(qw0), qw1, 1);
                let qx512 = _mm512_loadu_si512(x_ptr.add((sb_base + ib0) * 32) as *const __m512i);
                let neg_mask = _mm512_movepi8_mask(qw512);
                let abs_w = _mm512_abs_epi8(qw512);
                let sy = _mm512_mask_sub_epi8(qx512, neg_mask, zero512, qx512);
                let prod16 = _mm512_maddubs_epi16(abs_w, sy);
                let prod32 = _mm512_madd_epi16(prod16, ones16);
                blk_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod32), vscale, blk_acc);
            }
        }
        total = _mm512_fmadd_ps(blk_acc, _mm512_set1_ps(d), total);
    }
    _mm512_reduce_add_ps(total)
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_iq4_xs_q8_neon(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use std::arch::aarch64::*;
    let mut total = 0.0f32;
    let lut = unsafe { vld1q_s8(KVALUES_IQ4NL.as_ptr()) };
    let mask_low = unsafe { vdupq_n_u8(0x0F) };
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(136).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let sb_base = b * 8;
        let mut blk_sum = 0.0f32;

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl_s = ((ls as i32 - 32) as f32) * x_q8.scales[sb_base + ib];
            unsafe {
                let raw = vld1q_u8(qs.as_ptr().add(ib * 16));
                let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_low));
                let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
                let xp = x_ptr.add((sb_base + ib) * 32);
                let x0 = vld1q_s8(xp);
                let x1 = vld1q_s8(xp.add(16));

                let p0 = vmull_s8(vget_low_s8(lo), vget_low_s8(x0));
                let p1 = vmull_high_s8(lo, x0);
                let p2 = vmull_s8(vget_low_s8(hi), vget_low_s8(x1));
                let p3 = vmull_high_s8(hi, x1);
                let mut sum32 = vpaddlq_s16(p0);
                sum32 = vpadalq_s16(sum32, p1);
                sum32 = vpadalq_s16(sum32, p2);
                sum32 = vpadalq_s16(sum32, p3);
                let isum = vaddvq_s32(sum32);
                blk_sum += dl_s * (isum as f32);
            }
        }
        total += d * blk_sum;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_mxfp4_q8_avx2(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let lut = unsafe { _mm_loadu_si128(MXFP4_I8_X2_LUT.as_ptr() as *const __m128i) };
    let x_ptr = x_q8.qs.as_ptr();

    for (b, blk) in row_bytes.chunks_exact(17).enumerate() {
        let d_half = mxfp4_e8m0_scale(blk[0]) * 0.5 * x_q8.scales[b];
        let vd = _mm256_set1_ps(d_half);
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(1) as *const __m128i);
            let lo128 = _mm_shuffle_epi8(lut, _mm_and_si128(raw128, mask_low));
            let hi128 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low));
            let qw = _mm256_set_m128i(hi128, lo128);
            let qx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(madd_i8x32_avx2(qw, qx), vd, acc);
        }
    }
    unsafe { hsum256_ps(acc) }
}

// ---------------------------------------------------------------------------
// SSSE3 Integer SIMD Fallback for Pre-AVX2 Budget Laptops
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn hsum_epi32_ssse3(v: x86_intrinsics::__m128i) -> i32 {
    use x86_intrinsics::*;
    let hi64 = _mm_unpackhi_epi64(v, v);
    let sum64 = _mm_add_epi32(v, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0b01_01_01_01);
    let sum32 = _mm_add_epi32(sum64, hi32);
    _mm_cvtsi128_si32(sum32)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn madd_i8x16_ssse3(
    qw: x86_intrinsics::__m128i,
    qx: x86_intrinsics::__m128i,
) -> i32 {
    use x86_intrinsics::*;
    let ones16 = _mm_set1_epi16(1);
    let ax = _mm_sign_epi8(qw, qw);
    let sy = _mm_sign_epi8(qx, qw);
    let prod16 = _mm_maddubs_epi16(ax, sy);
    let prod32 = _mm_madd_epi16(prod16, ones16);
    unsafe { hsum_epi32_ssse3(prod32) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn madd_u8_i8x16_ssse3(
    uw: x86_intrinsics::__m128i,
    qx: x86_intrinsics::__m128i,
) -> i32 {
    use x86_intrinsics::*;
    let ones16 = _mm_set1_epi16(1);
    let prod16 = _mm_maddubs_epi16(uw, qx);
    let prod32 = _mm_madd_epi16(prod16, ones16);
    unsafe { hsum_epi32_ssse3(prod32) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn dot_q8_0_q8_ssse3(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = 0.0f32;
    let x_ptr = x_q8.qs.as_ptr();
    for (b, blk) in row_bytes.chunks_exact(34).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        unsafe {
            let wp = blk.as_ptr().add(2);
            let xp = x_ptr.add(b * 32);
            let s0 = madd_i8x16_ssse3(
                _mm_loadu_si128(wp as *const __m128i),
                _mm_loadu_si128(xp as *const __m128i),
            );
            let s1 = madd_i8x16_ssse3(
                _mm_loadu_si128(wp.add(16) as *const __m128i),
                _mm_loadu_si128(xp.add(16) as *const __m128i),
            );
            total += dw * x_q8.scales[b] * ((s0 + s1) as f32);
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn dot_q4_0_q8_ssse3(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = 0.0f32;
    let mask_low = _mm_set1_epi8(0x0F);
    let minus8 = _mm_set1_epi8(8);
    let x_ptr = x_q8.qs.as_ptr();
    for (b, blk) in row_bytes.chunks_exact(18).enumerate() {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        unsafe {
            let raw128 = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
            let lo128 = _mm_sub_epi8(_mm_and_si128(raw128, mask_low), minus8);
            let hi128 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low), minus8);
            let xp = x_ptr.add(b * 32);
            let s0 = madd_i8x16_ssse3(lo128, _mm_loadu_si128(xp as *const __m128i));
            let s1 = madd_i8x16_ssse3(hi128, _mm_loadu_si128(xp.add(16) as *const __m128i));
            total += dw * x_q8.scales[b] * ((s0 + s1) as f32);
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn dot_q4_k_q8_ssse3(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = 0.0f32;
    let mask_low = _mm_set1_epi8(0x0F);
    let x_ptr = x_q8.qs.as_ptr();
    for (b, blk) in row_bytes.chunks_exact(144).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let sb_base = b * 8;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let s1 = sb_base + is;
            let s2 = sb_base + is + 1;
            unsafe {
                let qp = qs.as_ptr().add(chunk * 32);
                let x1p = x_ptr.add(s1 * 32);
                let x2p = x_ptr.add(s2 * 32);
                let mut sum1 = 0i32;
                let mut sum2 = 0i32;
                for sub16 in 0..2 {
                    let raw = _mm_loadu_si128(qp.add(sub16 * 16) as *const __m128i);
                    let uw_lo = _mm_and_si128(raw, mask_low);
                    let uw_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_low);
                    sum1 += madd_u8_i8x16_ssse3(
                        uw_lo,
                        _mm_loadu_si128(x1p.add(sub16 * 16) as *const __m128i),
                    );
                    sum2 += madd_u8_i8x16_ssse3(
                        uw_hi,
                        _mm_loadu_si128(x2p.add(sub16 * 16) as *const __m128i),
                    );
                }
                total += (d * (sc1 as f32) * x_q8.scales[s1] * (sum1 as f32)
                    - dmin * (m1 as f32) * x_q8.bsums32[s1])
                    + (d * (sc2 as f32) * x_q8.scales[s2] * (sum2 as f32)
                        - dmin * (m2 as f32) * x_q8.bsums32[s2]);
            }
        }
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn dot_q6_k_q8_ssse3(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = 0.0f32;
    let mask_low = _mm_set1_epi8(0x0F);
    let mask_qh0 = _mm_set1_epi8(0x03);
    let mask_qh1 = _mm_set1_epi8(0x0C);
    let mask_qh2 = _mm_set1_epi8(0x30);
    let x_ptr = x_q8.qs.as_ptr();
    for (b, blk) in row_bytes.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let blk32_base = b * 8;
        let sub16_base = b * 16;
        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let sc_h = &scales[half * 8..half * 8 + 8];
            let sb32 = blk32_base + half * 4;
            let sb16 = sub16_base + half * 8;
            for is in 0..2 {
                let off = is * 16;
                unsafe {
                    let ql0 = _mm_loadu_si128(ql.as_ptr().add(half * 64 + off) as *const __m128i);
                    let ql1 = _mm_loadu_si128(ql.as_ptr().add(half * 64 + 32 + off) as *const __m128i);
                    let qh16 = _mm_loadu_si128(qh.as_ptr().add(half * 32 + off) as *const __m128i);
                    let uw1 = _mm_or_si128(
                        _mm_and_si128(ql0, mask_low),
                        _mm_slli_epi16(_mm_and_si128(qh16, mask_qh0), 4),
                    );
                    let uw2 = _mm_or_si128(
                        _mm_and_si128(ql1, mask_low),
                        _mm_slli_epi16(_mm_and_si128(qh16, mask_qh1), 2),
                    );
                    let uw3 = _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql0, 4), mask_low),
                        _mm_and_si128(qh16, mask_qh2),
                    );
                    let uw4 = _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql1, 4), mask_low),
                        _mm_and_si128(_mm_srli_epi16(qh16, 2), mask_qh2),
                    );
                    let xp = x_ptr.add((sb32) * 32 + off);
                    let d1 = madd_u8_i8x16_ssse3(uw1, _mm_loadu_si128(xp as *const __m128i));
                    let d2 = madd_u8_i8x16_ssse3(uw2, _mm_loadu_si128(xp.add(32) as *const __m128i));
                    let d3 = madd_u8_i8x16_ssse3(uw3, _mm_loadu_si128(xp.add(64) as *const __m128i));
                    let d4 = madd_u8_i8x16_ssse3(uw4, _mm_loadu_si128(xp.add(96) as *const __m128i));
                    let s1 = (sc_h[is] as i8) as f32;
                    let s2 = (sc_h[is + 2] as i8) as f32;
                    let s3 = (sc_h[is + 4] as i8) as f32;
                    let s4 = (sc_h[is + 6] as i8) as f32;
                    blk_sum += s1 * (x_q8.scales[sb32] * (d1 as f32) - 32.0 * x_q8.bsums16[sb16 + is]);
                    blk_sum += s2 * (x_q8.scales[sb32 + 1] * (d2 as f32) - 32.0 * x_q8.bsums16[sb16 + 2 + is]);
                    blk_sum += s3 * (x_q8.scales[sb32 + 2] * (d3 as f32) - 32.0 * x_q8.bsums16[sb16 + 4 + is]);
                    blk_sum += s4 * (x_q8.scales[sb32 + 3] * (d4 as f32) - 32.0 * x_q8.bsums16[sb16 + 6 + is]);
                }
            }
        }
        total += d * blk_sum;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn dot_iq4_xs_q8_ssse3(row_bytes: &[u8], x_q8: &QuantizedActivationQ8) -> f32 {
    use x86_intrinsics::*;
    let mut total = 0.0f32;
    let mask_low = _mm_set1_epi8(0x0F);
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
    let x_ptr = x_q8.qs.as_ptr();
    for (b, blk) in row_bytes.chunks_exact(136).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let sb_base = b * 8;
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
            let dl = d * ((ls as i32 - 32) as f32) * x_q8.scales[sb_base + ib];
            unsafe {
                let raw128 = _mm_loadu_si128(qs.as_ptr().add(ib * 16) as *const __m128i);
                let lo128 = _mm_shuffle_epi8(lut, _mm_and_si128(raw128, mask_low));
                let hi128 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw128, 4), mask_low));
                let xp = x_ptr.add((sb_base + ib) * 32);
                let s0 = madd_i8x16_ssse3(lo128, _mm_loadu_si128(xp as *const __m128i));
                let s1 = madd_i8x16_ssse3(hi128, _mm_loadu_si128(xp.add(16) as *const __m128i));
                total += dl * ((s0 + s1) as f32);
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut ab = 0.0f64;
        let mut aa = 0.0f64;
        let mut bb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            ab += xf * yf;
            aa += xf * xf;
            bb += yf * yf;
        }
        (ab / (aa.sqrt() * bb.sqrt()).max(1e-12)) as f32
    }

    #[test]
    fn k_and_iq4_xs_quantizers_roundtrip_with_high_cosine_accuracy() {
        let n = 512usize;
        let src: Vec<f32> = (0..n)
            .map(|i| (((i * 73 + 17) % 200) as f32 - 100.0) * 0.015)
            .collect();

        for (ty, min_cos) in [
            (GgmlType::F16, 0.9999f32),
            (GgmlType::Q8_0, 0.9995),
            (GgmlType::Q4_0, 0.992),
            (GgmlType::Q4_K, 0.994),
            (GgmlType::Q5_K, 0.998),
            (GgmlType::Q6_K, 0.9994),
            (GgmlType::IQ4_XS, 0.993),
        ] {
            let bsz = row_byte_size(ty, n).unwrap();
            let mut qbuf = vec![0u8; bsz];
            quantize_row(&src, &mut qbuf, ty).unwrap();
            let mut dec = vec![0.0f32; n];
            dequantize_row(&qbuf, ty, &mut dec).unwrap();
            let cos = cosine_sim(&src, &dec);
            assert!(
                cos > min_cos,
                "quantize/dequantize {ty:?} cosine {cos:.5} below {min_cos:.5}"
            );
        }
    }

    #[test]
    fn iq4_xs_simd_q8_matches_scalar_within_tolerance() {
        let n = 2048usize;
        let w: Vec<f32> = (0..n)
            .map(|i| (((i * 37 + 11) % 199) as f32 - 99.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..n)
            .map(|i| (((i * 53 + 7) % 151) as f32 - 75.0) * 0.018)
            .collect();
        let mut qbuf = vec![0u8; row_byte_size(GgmlType::IQ4_XS, n).unwrap()];
        quantize_f32_to_iq4_xs(&w, &mut qbuf).unwrap();

        let x_q8 = QuantizedActivationQ8::from_f32_slice(&x).unwrap();
        let scalar = dot_iq4_xs_q8_scalar(&qbuf, &x_q8);
        let simd = vec_dot_q8_activated(&qbuf, GgmlType::IQ4_XS, &x_q8).unwrap();
        let rel = (simd - scalar).abs() / scalar.abs().max(1e-3);
        assert!(
            rel < 1e-3,
            "IQ4_XS SIMD={simd:.4} vs scalar={scalar:.4} (rel={rel:.6})"
        );
    }
}
