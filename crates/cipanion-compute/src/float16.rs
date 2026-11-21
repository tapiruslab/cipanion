//! Exact zero-dependency IEEE 754 `f16` (binary16) and `bf16` (bfloat16) conversions.

/// Converts an IEEE 754 binary16 bit pattern (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Converts an `f32` to IEEE 754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let half_exp = ((unbiased + 15) as u32) << 10;
        let mant_shifted = mant >> 13;
        let rem = mant & 0x1FFF;
        let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (mant_shifted & 1) != 0));
        return sign | ((half_exp + mant_shifted + round) as u16);
    }

    if unbiased >= -24 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let mant_shifted = full_mant >> shift;
        let half_bit = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let round = u32::from(rem > half_bit || (rem == half_bit && (mant_shifted & 1) != 0));
        return sign | ((mant_shifted + round) as u16);
    }

    if unbiased == -25 && mant > 0 {
        return sign | 1;
    }

    sign
}

/// Converts a bfloat16 bit pattern (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts an `f32` to bfloat16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}
