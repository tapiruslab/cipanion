//! IQ1/IQ2/IQ3 and TQ1/TQ2 GGML block dequantization and fused dot-product kernels.

use crate::float16::f16_to_f32;
use crate::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XXS,
};

#[inline(always)]
fn sign_bit_multiplier(sign_byte: u8, bit: usize) -> f32 {
    if ((sign_byte >> bit) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

#[inline(always)]
fn dequant_grid8_signed(grid: &[u8; 8], sign_byte: u8, db: f32, dst: &mut [f32]) {
    for k in 0..8 {
        dst[k] = db * (grid[k] as f32) * sign_bit_multiplier(sign_byte, k);
    }
}

#[inline(always)]
fn dot_grid8_signed(grid: &[u8; 8], sign_byte: u8, x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for k in 0..8 {
        sum += (grid[k] as f32) * sign_bit_multiplier(sign_byte, k) * x[k];
    }
    sum
}

#[inline(always)]
fn dequant_grid4_signed(grid: &[u8; 4], sign_nibble: u8, db: f32, dst: &mut [f32]) {
    for k in 0..4 {
        dst[k] = db * (grid[k] as f32) * sign_bit_multiplier(sign_nibble, k);
    }
}

#[inline(always)]
fn dot_grid4_signed(grid: &[u8; 4], sign_nibble: u8, x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for k in 0..4 {
        sum += (grid[k] as f32) * sign_bit_multiplier(sign_nibble, k) * x[k];
    }
    sum
}

#[inline(always)]
fn dequant_iq1_8(grid_idx: usize, delta: f32, dl: f32, dst: &mut [f32]) {
    let grid = &IQ1S_GRID[grid_idx];
    for k in 0..8 {
        dst[k] = dl * ((grid[k] as f32) + delta);
    }
}

#[inline(always)]
fn dot_iq1_8(grid_idx: usize, delta: f32, x: &[f32]) -> f32 {
    let grid = &IQ1S_GRID[grid_idx];
    let mut sum = 0.0f32;
    for k in 0..8 {
        sum += ((grid[k] as f32) + delta) * x[k];
    }
    sum
}

#[inline]
fn unpack_tq1_0_block(blk: &[u8], out: &mut [i8; 256]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let mut idx = 0usize;
    for &p in &POW3 {
        for &b in &blk[..32] {
            out[idx] = (((b.wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
            idx += 1;
        }
    }
    for &p in &POW3 {
        for &b in &blk[32..48] {
            out[idx] = (((b.wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
            idx += 1;
        }
    }
    for &p in &POW3[..4] {
        for &b in &blk[48..52] {
            out[idx] = (((b.wrapping_mul(p) as u16) * 3) >> 8) as i8 - 1;
            idx += 1;
        }
    }
}

pub(crate) fn dequantize_tq1_0(src: &[u8], dst: &mut [f32]) {
    let mut qs = [0i8; 256];
    for (blk, out) in src.chunks_exact(54).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
        unpack_tq1_0_block(blk, &mut qs);
        for (o, &q) in out.iter_mut().zip(qs.iter()) {
            *o = d * (q as f32);
        }
    }
}

pub(crate) fn dot_tq1_0(src: &[u8], x: &[f32]) -> f32 {
    let mut qs = [0i8; 256];
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(54).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
        unpack_tq1_0_block(blk, &mut qs);
        let mut s = 0.0f32;
        for (&xv, &q) in xc.iter().zip(qs.iter()) {
            s += (q as f32) * xv;
        }
        total += d * s;
    }
    total
}

#[inline]
fn unpack_tq2_0_block(blk: &[u8], out: &mut [i8; 256]) {
    let mut idx = 0usize;
    for chunk in 0..2 {
        let base = chunk * 32;
        for shift in [0u8, 2, 4, 6] {
            for j in 0..32 {
                out[idx] = ((blk[base + j] >> shift) & 0x03) as i8 - 1;
                idx += 1;
            }
        }
    }
}

pub(crate) fn dequantize_tq2_0(src: &[u8], dst: &mut [f32]) {
    let mut qs = [0i8; 256];
    for (blk, out) in src.chunks_exact(66).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[64], blk[65]]));
        unpack_tq2_0_block(blk, &mut qs);
        for (o, &q) in out.iter_mut().zip(qs.iter()) {
            *o = d * (q as f32);
        }
    }
}

pub(crate) fn dot_tq2_0(src: &[u8], x: &[f32]) -> f32 {
    let mut qs = [0i8; 256];
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(66).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[64], blk[65]]));
        unpack_tq2_0_block(blk, &mut qs);
        let mut s = 0.0f32;
        for (&xv, &q) in xc.iter().zip(qs.iter()) {
            s += (q as f32) * xv;
        }
        total += d * s;
    }
    total
}

pub(crate) fn dequantize_iq2_xxs(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(66).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let w0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let w1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let db = d * (0.5 + ((w1 >> 28) as f32)) * 0.25;
            for l in 0..4 {
                let grid_idx = ((w0 >> (8 * l)) & 0xFF) as usize;
                let sign_byte = KSIGNS_IQ2XXS[((w1 >> (7 * l)) & 0x7F) as usize];
                let dst_off = ib32 * 32 + l * 8;
                dequant_grid8_signed(
                    &IQ2XXS_GRID[grid_idx],
                    sign_byte,
                    db,
                    &mut out[dst_off..dst_off + 8],
                );
            }
        }
    }
}

pub(crate) fn dot_iq2_xxs(src: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(66).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut blk_sum = 0.0f32;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let w0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let w1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let mut sub_sum = 0.0f32;
            for l in 0..4 {
                let grid_idx = ((w0 >> (8 * l)) & 0xFF) as usize;
                let sign_byte = KSIGNS_IQ2XXS[((w1 >> (7 * l)) & 0x7F) as usize];
                let x_off = ib32 * 32 + l * 8;
                sub_sum += dot_grid8_signed(
                    &IQ2XXS_GRID[grid_idx],
                    sign_byte,
                    &xc[x_off..x_off + 8],
                );
            }
            blk_sum += (0.5 + ((w1 >> 28) as f32)) * sub_sum;
        }
        total += (d * 0.25) * blk_sum;
    }
    total
}

pub(crate) fn dequantize_iq2_xs(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(74).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        for ib in 0..16 {
            let scale_nibble = (scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            let db = d * (0.5 + (scale_nibble as f32)) * 0.25;
            for l in 0..2 {
                let q_off = (2 * ib + l) * 2;
                let q = u16::from_le_bytes([qs[q_off], qs[q_off + 1]]);
                let grid_idx = (q & 511) as usize;
                let sign_byte = KSIGNS_IQ2XXS[(q >> 9) as usize];
                let dst_off = ib * 16 + l * 8;
                dequant_grid8_signed(
                    &IQ2XS_GRID[grid_idx],
                    sign_byte,
                    db,
                    &mut out[dst_off..dst_off + 8],
                );
            }
        }
    }
}

pub(crate) fn dot_iq2_xs(src: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(74).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        let mut blk_sum = 0.0f32;
        for ib in 0..16 {
            let scale_nibble = (scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            let mut sub_sum = 0.0f32;
            for l in 0..2 {
                let q_off = (2 * ib + l) * 2;
                let q = u16::from_le_bytes([qs[q_off], qs[q_off + 1]]);
                let grid_idx = (q & 511) as usize;
                let sign_byte = KSIGNS_IQ2XXS[(q >> 9) as usize];
                let x_off = ib * 16 + l * 8;
                sub_sum += dot_grid8_signed(
                    &IQ2XS_GRID[grid_idx],
                    sign_byte,
                    &xc[x_off..x_off + 8],
                );
            }
            blk_sum += (0.5 + (scale_nibble as f32)) * sub_sum;
        }
        total += (d * 0.25) * blk_sum;
    }
    total
}

pub(crate) fn dequantize_iq2_s(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(82).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib in 0..16 {
            let scale_nibble = (scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            let db = d * (0.5 + (scale_nibble as f32)) * 0.25;
            for l in 0..2 {
                let idx = 2 * ib + l;
                let hi = ((qh[idx / 4] >> (2 * (idx & 3))) & 0x03) as usize;
                let grid_idx = (qs[idx] as usize) | (hi << 8);
                let dst_off = idx * 8;
                dequant_grid8_signed(
                    &IQ2S_GRID[grid_idx],
                    signs[idx],
                    db,
                    &mut out[dst_off..dst_off + 8],
                );
            }
        }
    }
}

pub(crate) fn dot_iq2_s(src: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(82).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut blk_sum = 0.0f32;
        for ib in 0..16 {
            let scale_nibble = (scales[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            let mut sub_sum = 0.0f32;
            for l in 0..2 {
                let idx = 2 * ib + l;
                let hi = ((qh[idx / 4] >> (2 * (idx & 3))) & 0x03) as usize;
                let grid_idx = (qs[idx] as usize) | (hi << 8);
                let x_off = idx * 8;
                sub_sum += dot_grid8_signed(&IQ2S_GRID[grid_idx], signs[idx], &xc[x_off..x_off + 8]);
            }
            blk_sum += (0.5 + (scale_nibble as f32)) * sub_sum;
        }
        total += (d * 0.25) * blk_sum;
    }
    total
}

pub(crate) fn dequantize_iq3_xxs(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(98).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales = &blk[66..98];
        for ib32 in 0..8 {
            let sc_off = ib32 * 4;
            let w = u32::from_le_bytes([
                scales[sc_off],
                scales[sc_off + 1],
                scales[sc_off + 2],
                scales[sc_off + 3],
            ]);
            let db = d * (0.5 + ((w >> 28) as f32)) * 0.5;
            for l in 0..4 {
                let sign_byte = KSIGNS_IQ2XXS[((w >> (7 * l)) & 0x7F) as usize];
                let q_idx = ib32 * 8 + 2 * l;
                let dst_off = ib32 * 32 + l * 8;
                dequant_grid4_signed(
                    &IQ3XXS_GRID[qs[q_idx] as usize],
                    sign_byte,
                    db,
                    &mut out[dst_off..dst_off + 4],
                );
                dequant_grid4_signed(
                    &IQ3XXS_GRID[qs[q_idx + 1] as usize],
                    sign_byte >> 4,
                    db,
                    &mut out[dst_off + 4..dst_off + 8],
                );
            }
        }
    }
}

pub(crate) fn dot_iq3_xxs(src: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(98).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales = &blk[66..98];
        let mut blk_sum = 0.0f32;
        for ib32 in 0..8 {
            let sc_off = ib32 * 4;
            let w = u32::from_le_bytes([
                scales[sc_off],
                scales[sc_off + 1],
                scales[sc_off + 2],
                scales[sc_off + 3],
            ]);
            let mut sub_sum = 0.0f32;
            for l in 0..4 {
                let sign_byte = KSIGNS_IQ2XXS[((w >> (7 * l)) & 0x7F) as usize];
                let q_idx = ib32 * 8 + 2 * l;
                let x_off = ib32 * 32 + l * 8;
                sub_sum += dot_grid4_signed(
                    &IQ3XXS_GRID[qs[q_idx] as usize],
                    sign_byte,
                    &xc[x_off..x_off + 4],
                );
                sub_sum += dot_grid4_signed(
                    &IQ3XXS_GRID[qs[q_idx + 1] as usize],
                    sign_byte >> 4,
                    &xc[x_off + 4..x_off + 8],
                );
            }
            blk_sum += (0.5 + ((w >> 28) as f32)) * sub_sum;
        }
        total += (d * 0.5) * blk_sum;
    }
    total
}

pub(crate) fn dequantize_iq3_s(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        for ib32 in 0..8 {
            let scale_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
            let db = d * (1 + 2 * (scale_nibble as i32)) as f32;
            for l in 0..4 {
                let sign_byte = signs[ib32 * 4 + l];
                let q_idx0 = ib32 * 8 + 2 * l;
                let q_idx1 = q_idx0 + 1;
                let g0 = (qs[q_idx0] as usize) | ((((qh[q_idx0 / 8] >> (q_idx0 & 7)) & 1) as usize) << 8);
                let g1 = (qs[q_idx1] as usize) | ((((qh[q_idx1 / 8] >> (q_idx1 & 7)) & 1) as usize) << 8);
                let dst_off = ib32 * 32 + l * 8;
                dequant_grid4_signed(&IQ3S_GRID[g0], sign_byte, db, &mut out[dst_off..dst_off + 4]);
                dequant_grid4_signed(
                    &IQ3S_GRID[g1],
                    sign_byte >> 4,
                    db,
                    &mut out[dst_off + 4..dst_off + 8],
                );
            }
        }
    }
}

pub(crate) fn dot_iq3_s(src: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(110).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut blk_sum = 0.0f32;
        for ib32 in 0..8 {
            let scale_nibble = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
            let mut sub_sum = 0.0f32;
            for l in 0..4 {
                let sign_byte = signs[ib32 * 4 + l];
                let q_idx0 = ib32 * 8 + 2 * l;
                let q_idx1 = q_idx0 + 1;
                let g0 = (qs[q_idx0] as usize) | ((((qh[q_idx0 / 8] >> (q_idx0 & 7)) & 1) as usize) << 8);
                let g1 = (qs[q_idx1] as usize) | ((((qh[q_idx1 / 8] >> (q_idx1 & 7)) & 1) as usize) << 8);
                let x_off = ib32 * 32 + l * 8;
                sub_sum += dot_grid4_signed(&IQ3S_GRID[g0], sign_byte, &xc[x_off..x_off + 4]);
                sub_sum += dot_grid4_signed(&IQ3S_GRID[g1], sign_byte >> 4, &xc[x_off + 4..x_off + 8]);
            }
            blk_sum += ((1 + 2 * (scale_nibble as i32)) as f32) * sub_sum;
        }
        total += d * blk_sum;
    }
    total
}

pub(crate) fn dequantize_iq1_s(src: &[u8], dst: &mut [f32]) {
    const IQ1_DELTA: f32 = 0.125;
    for (blk, out) in src.chunks_exact(50).zip(dst.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let qh = &blk[34..50];
        for ib in 0..8 {
            let w = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
            let dl = d * (2 * ((w >> 12) & 7) + 1) as f32;
            let delta = if (w & 0x8000) == 0 { IQ1_DELTA } else { -IQ1_DELTA };
            for l in 0..4 {
                let idx = ib * 4 + l;
                let hi = (((w >> (3 * l)) & 7) as usize) << 8;
                let grid_idx = (qs[idx] as usize) | hi;
                let dst_off = idx * 8;
                dequant_iq1_8(grid_idx, delta, dl, &mut out[dst_off..dst_off + 8]);
            }
        }
    }
}

pub(crate) fn dot_iq1_s(src: &[u8], x: &[f32]) -> f32 {
    const IQ1_DELTA: f32 = 0.125;
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(50).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let qh = &blk[34..50];
        let mut blk_sum = 0.0f32;
        for ib in 0..8 {
            let w = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
            let sc = (2 * ((w >> 12) & 7) + 1) as f32;
            let delta = if (w & 0x8000) == 0 { IQ1_DELTA } else { -IQ1_DELTA };
            let mut sub_sum = 0.0f32;
            for l in 0..4 {
                let idx = ib * 4 + l;
                let hi = (((w >> (3 * l)) & 7) as usize) << 8;
                let grid_idx = (qs[idx] as usize) | hi;
                let x_off = idx * 8;
                sub_sum += dot_iq1_8(grid_idx, delta, &xc[x_off..x_off + 8]);
            }
            blk_sum += sc * sub_sum;
        }
        total += d * blk_sum;
    }
    total
}

#[inline]
fn decode_iq1_m_scales(scales_bytes: &[u8]) -> (f32, [u16; 16]) {
    let mut s = [0u16; 4];
    for (i, out) in s.iter_mut().enumerate() {
        *out = u16::from_le_bytes([scales_bytes[2 * i], scales_bytes[2 * i + 1]]);
    }
    let d_bits = ((s[0] & 0xF000) >> 12)
        | ((s[1] & 0xF000) >> 8)
        | ((s[2] & 0xF000) >> 4)
        | (s[3] & 0xF000);
    let d = f16_to_f32(d_bits);
    let mut sc = [0u16; 16];
    for i in 0..4 {
        for j in 0..4 {
            sc[i * 4 + j] = (s[i] >> (3 * j)) & 0x07;
        }
    }
    (d, sc)
}

pub(crate) fn dequantize_iq1_m(src: &[u8], dst: &mut [f32]) {
    const IQ1_DELTA: f32 = 0.125;
    for (blk, out) in src.chunks_exact(56).zip(dst.chunks_exact_mut(256)) {
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let (d, sc) = decode_iq1_m_scales(&blk[48..56]);
        for (j, &s_val) in sc.iter().enumerate() {
            let dl = d * (2 * s_val + 1) as f32;
            for l in 0..2 {
                let idx = 2 * j + l;
                let nibble = (qh[idx / 2] >> (4 * (idx & 1))) & 0x0F;
                let grid_idx = (qs[idx] as usize) | (((nibble & 0x07) as usize) << 8);
                let delta = if (nibble & 0x08) == 0 {
                    IQ1_DELTA
                } else {
                    -IQ1_DELTA
                };
                let dst_off = idx * 8;
                dequant_iq1_8(grid_idx, delta, dl, &mut out[dst_off..dst_off + 8]);
            }
        }
    }
}

pub(crate) fn dot_iq1_m(src: &[u8], x: &[f32]) -> f32 {
    const IQ1_DELTA: f32 = 0.125;
    let mut total = 0.0f32;
    for (blk, xc) in src.chunks_exact(56).zip(x.chunks_exact(256)) {
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let (d, sc) = decode_iq1_m_scales(&blk[48..56]);
        let mut blk_sum = 0.0f32;
        for (j, &s_val) in sc.iter().enumerate() {
            let mut sub_sum = 0.0f32;
            for l in 0..2 {
                let idx = 2 * j + l;
                let nibble = (qh[idx / 2] >> (4 * (idx & 1))) & 0x0F;
                let grid_idx = (qs[idx] as usize) | (((nibble & 0x07) as usize) << 8);
                let delta = if (nibble & 0x08) == 0 {
                    IQ1_DELTA
                } else {
                    -IQ1_DELTA
                };
                let x_off = idx * 8;
                sub_sum += dot_iq1_8(grid_idx, delta, &xc[x_off..x_off + 8]);
            }
            blk_sum += ((2 * s_val + 1) as f32) * sub_sum;
        }
        total += d * blk_sum;
    }
    total
}
