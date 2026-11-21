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

/// Computes the dot product of two equal-length `f32` slices, using AVX2+FMA when available on x86_64.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 16 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Guarded by runtime CPU feature detection (`avx2` + `fma`).
            return unsafe { dot_f32_avx2_fma(a, b) };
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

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

    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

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

fn dot_q4_0(row_bytes: &[u8], x: &[f32]) -> f32 {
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

fn dot_q4_1(row_bytes: &[u8], x: &[f32]) -> f32 {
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

fn dot_q4_k(row_bytes: &[u8], x: &[f32]) -> f32 {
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
