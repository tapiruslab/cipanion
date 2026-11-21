//! GGML block dequantization, quantization helpers, and fused quantized dot-product kernels.
//!
//! Block byte layouts match the GGUF/GGML specification for `F32`, `F16`, `BF16`,
//! `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`.

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::float16::{bf16_to_f32, f16_to_f32, f32_to_f16};

/// Returns `true` if `ty` is currently supported by Cipanion's dequantization & dot-product kernels.
#[inline]
pub const fn is_supported_quant(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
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
        GgmlType::Q4_0 => dequantize_q4_0(src, dst),
        GgmlType::Q4_1 => dequantize_q4_1(src, dst),
        GgmlType::Q5_0 => dequantize_q5_0(src, dst),
        GgmlType::Q8_0 => dequantize_q8_0(src, dst),
        GgmlType::Q4_K => dequantize_q4_k(src, dst),
        GgmlType::Q5_K => dequantize_q5_k(src, dst),
        GgmlType::Q6_K => dequantize_q6_k(src, dst),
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
        GgmlType::Q4_0 => dot_q4_0(row_bytes, x),
        GgmlType::Q4_1 => dot_q4_1(row_bytes, x),
        GgmlType::Q5_0 => dot_q5_0(row_bytes, x),
        GgmlType::Q8_0 => dot_q8_0(row_bytes, x),
        GgmlType::Q4_K => dot_q4_k(row_bytes, x),
        GgmlType::Q5_K => dot_q5_k(row_bytes, x),
        GgmlType::Q6_K => dot_q6_k(row_bytes, x),
        _ => 0.0,
    }
}

/// Computes the dot product of two equal-length `f32` slices, using AVX2+FMA or ARM64 NEON when available.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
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

fn dot_q8_0(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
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
