//! Number formats the model uses, and the exact rounding rules every backend
//! must follow.
//!
//! The reference (PyTorch, bfloat16 activations) rounds every intermediate
//! result to bfloat16 with round-to-nearest-even. SquatchServe backends do the
//! same at the same points (documented on each `Backend` op), and accumulate
//! sums in float32. That is what makes greedy output match the reference word
//! for word: the only remaining differences come from adding numbers in a
//! different order.

/// Round a float32 to the nearest bfloat16 (ties to even), returned as f32.
/// NaN stays NaN; infinities stay infinite.
#[inline(always)]
pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_bits(x))
}

/// float32 -> bfloat16 bits, round to nearest even.
#[inline(always)]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        // keep it a quiet NaN with the same sign
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// bfloat16 bits -> float32 (exact).
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// float64 -> bfloat16, rounding once (not via f32), returned as f64.
/// Used only by the float64 checking mode, which normally doesn't round at
/// all; kept for tests.
pub fn round_bf16_f64(x: f64) -> f64 {
    round_bf16(x as f32) as f64
}

/// FP8 E4M3 ("float8_e4m3fn": no infinities, 0x7F/0xFF are NaN) -> float32.
/// Exact: every E4M3 value is representable in bfloat16 and float32.
#[inline(always)]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    FP8_E4M3_TABLE[b as usize]
}

/// All 256 E4M3 values, built at compile time.
pub static FP8_E4M3_TABLE: [f32; 256] = build_fp8_table();

const fn build_fp8_table() -> [f32; 256] {
    let mut t = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u32;
        let sign = (b >> 7) & 1;
        let exp = (b >> 3) & 0xF;
        let man = b & 0x7;
        let mag: f32 = if exp == 0xF && man == 0x7 {
            f32::NAN
        } else if exp == 0 {
            // subnormal: man/8 * 2^-6
            (man as f32) * (1.0 / 512.0)
        } else {
            // (1 + man/8) * 2^(exp-7), built from bits: f32 exponent = exp - 7 + 127
            f32::from_bits(((exp + 120) << 23) | (man << 20))
        };
        t[i] = if sign == 1 { -mag } else { mag };
        i += 1;
    }
    t
}

/// Dequantize one block-scaled FP8 weight element exactly as the reference
/// does when it loads the FP8 checkpoint: `bfloat16(float32(fp8) * scale)`.
#[inline(always)]
pub fn dequant_fp8(b: u8, scale: f32) -> f32 {
    round_bf16(fp8_e4m3_to_f32(b) * scale)
}

/// SiLU in float32 (x * sigmoid(x)), the way PyTorch computes it.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// PyTorch's softplus with its default threshold of 20.
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_ties_to_even() {
        // 1 + 2^-8 is exactly halfway between 1 and 1 + 2^-7: rounds to 1 (even)
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0);
        // 1 + 3*2^-8 is halfway between 1+2^-7 and 1+2^-6: rounds up to even (1+2^-6)
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);
        assert_eq!(round_bf16(-2.5), -2.5);
        assert!(round_bf16(f32::NAN).is_nan());
        assert_eq!(round_bf16(f32::INFINITY), f32::INFINITY);
        // largest finite f32 rounds to infinity in bf16
        assert_eq!(round_bf16(f32::MAX), f32::INFINITY);
    }

    #[test]
    fn fp8_table_known_values() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0); // exp 7, man 0
        assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0); // largest normal
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0); // smallest subnormal
        assert_eq!(fp8_e4m3_to_f32(0x08), 1.0 / 64.0); // smallest normal 2^-6
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());
        // every finite value is exact in bf16
        for b in 0..=255u8 {
            let v = fp8_e4m3_to_f32(b);
            if v.is_finite() {
                assert_eq!(round_bf16(v), v);
            }
        }
    }
}
