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

/// An IEEE half (binary16) bit pattern as float32 (exact, subnormals included).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: m * 2^-24, exact in float32
            let v = m as f32 * f32::from_bits(0x3380_0000);
            return if sign != 0 { -v } else { v };
        }
        (31, 0) => sign | 0x7F80_0000,
        (31, m) => sign | 0x7FC0_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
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

/// E2M1 (FP4) values: bit 3 is the sign, bits 0-2 index the magnitudes.
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The effective bf16 weight of NVFP4 column `i` of a packed row
/// (`LinearWeight::Nvfp4`).
pub fn nvfp4_weight(packed: &[u8], scales: &[u8], global: f32, i: usize) -> f32 {
    let b = packed[i / 2];
    let nib = if i % 2 == 0 { b & 0xF } else { b >> 4 };
    round_bf16(E2M1[nib as usize] * (fp8_e4m3_to_f32(scales[i / 16]) * global))
}

/// The nearest E4M3 value (ties to even), saturating at ±448; NaN stays NaN.
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0 };
    let a = v.abs();
    if a >= 464.0 {
        return sign | 0x7E; // beyond halfway to the next step: saturate
    }
    let code = if a < 0.015625 {
        // subnormals (and 0): steps of 2^-9; code q is q * 2^-9 (q = 8 is 2^-6)
        let q = a * 512.0; // exact: a power-of-two scaling
        let f = q.floor();
        let frac = q - f;
        (if frac > 0.5 || (frac == 0.5 && f as u32 % 2 == 1) { f + 1.0 } else { f }) as u8
    } else {
        // normals: round the f32 mantissa to 3 bits, ties to even
        let bits = a.to_bits();
        let lsb = (bits >> 20) & 1;
        let bits = bits + 0x7FFFF + lsb;
        let e = ((bits >> 23) as i32) - 127 + 7;
        let m = (bits >> 20) & 7;
        if e > 15 || (e == 15 && m == 7) {
            0x7E
        } else {
            ((e as u32) << 3 | m) as u8
        }
    };
    sign | code
}

/// FP8 block quantization of a row-major `[rows, cols]` matrix: per block
/// of `block` the scale is amax / 448. Returns (E4M3 bytes, float32 scales
/// `[ceil(rows/b0), ceil(cols/b1)]`).
pub fn quantize_fp8_block(v: &[f32], rows: usize, cols: usize, block: [usize; 2]) -> (Vec<u8>, Vec<f32>) {
    let (b0, b1) = (block[0], block[1]);
    let (sr, sc) = (rows.div_ceil(b0), cols.div_ceil(b1));
    let mut scales = vec![1.0f32; sr * sc];
    for (bi, s) in scales.iter_mut().enumerate() {
        let (r0, c0) = ((bi / sc) * b0, (bi % sc) * b1);
        let mut amax = 0.0f32;
        for r in r0..(r0 + b0).min(rows) {
            for &x in &v[r * cols + c0..r * cols + (c0 + b1).min(cols)] {
                amax = amax.max(x.abs());
            }
        }
        if amax > 0.0 {
            *s = amax / 448.0;
        }
    }
    let q = v.iter().enumerate().map(|(i, &x)| f32_to_fp8_e4m3(x / scales[(i / cols / b0) * sc + (i % cols) / b1])).collect();
    (q, scales)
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

/// Elements per scale in an MXFP8 weight (OCP microscaling: E4M3 values,
/// one E8M0 scale per 32 consecutive elements of a row).
pub const MXFP8_GROUP: usize = 32;

/// The float32 scales of an MXFP8 weight `[rows, cols]` (`w`, E4M3 bytes)
/// from its E8M0 scale bytes `[rows, cols / 32]`: code `e` means `2^(e-127)`,
/// exact in float32, so the weight becomes a block-scaled FP8 weight with
/// block `[1, 32]` and dequantizes to the same numbers.
///
/// Refused: the NaN code 255; a code above 246 (448 · 2^120 would overflow
/// bfloat16); and a code below 10 in a group that holds a nonzero weight
/// (the smallest E4M3 value, 2^-9, times 2^(e-127) would be subnormal, which
/// GPU conversions flush to zero; a group of zeros may carry any scale).
pub fn mxfp8_scales(scale: &[u8], w: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if cols % MXFP8_GROUP != 0 || scale.len() != rows * (cols / MXFP8_GROUP) || w.len() != rows * cols {
        return Err(format!("MXFP8 sizes don't fit [{rows}, {cols}]: {} weight bytes, {} scales", w.len(), scale.len()));
    }
    scale
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            let nonzero = || w[i * MXFP8_GROUP..(i + 1) * MXFP8_GROUP].iter().any(|b| b & 0x7F != 0);
            if e == 255 {
                Err(format!("scale {i} is NaN (E8M0 code 255)"))
            } else if e > 246 {
                Err(format!("scale {i} is 2^{} (too large)", e as i32 - 127))
            } else if e < 10 && nonzero() {
                Err(format!("scale {i} is 2^{} on nonzero weights (too small)", e as i32 - 127))
            } else {
                Ok(f32::from_bits(if e == 0 { 1 << 22 } else { (e as u32) << 23 }))
            }
        })
        .collect()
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
    #[test]
    fn fp8_encode_round_trips_and_rounds_to_nearest() {
        use super::*;
        // every finite code decodes and encodes back to itself
        for b in 0u8..=255 {
            if b & 0x7F == 0x7F {
                continue;
            }
            let v = fp8_e4m3_to_f32(b);
            let back = f32_to_fp8_e4m3(v);
            assert!(back == b || (v == 0.0 && back & 0x7F == 0), "code {b:#x} ({v}) -> {back:#x}");
        }
        // values between codes go to the nearer one (ties: even mantissa)
        let codes: Vec<f32> = (0u8..0x7F).map(fp8_e4m3_to_f32).collect();
        for w in codes.windows(2) {
            let mid = (w[0] + w[1]) / 2.0;
            let lo = f32_to_fp8_e4m3(w[0]);
            let got = f32_to_fp8_e4m3(mid);
            let even = if lo & 1 == 0 { lo } else { lo + 1 };
            assert_eq!(got, even, "midpoint {mid}");
            assert_eq!(f32_to_fp8_e4m3(mid * 0.999_999), lo);
        }
        assert_eq!(f32_to_fp8_e4m3(1e6), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1e6), 0xFE);
    }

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

#[cfg(test)]
mod fp8_encode_tests {
    use super::*;
    #[test]
    fn encode_matches_the_nearest_value() {
        // every value round-trips, and midpoints go to the even code
        for c in 0u8..=0x7E {
            let v = fp8_e4m3_to_f32(c);
            assert_eq!(f32_to_fp8_e4m3(v), c, "{v}");
            assert_eq!(f32_to_fp8_e4m3(-v), c | 0x80, "-{v}");
            if c < 0x7E {
                let mid = (v + fp8_e4m3_to_f32(c + 1)) / 2.0;
                let want = if c % 2 == 0 { c } else { c + 1 };
                assert_eq!(f32_to_fp8_e4m3(mid), want, "midpoint after {v}");
                let near = mid - (fp8_e4m3_to_f32(c + 1) - v) / 8.0;
                assert_eq!(f32_to_fp8_e4m3(near), c, "just below the midpoint after {v}");
            }
        }
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
    }
}

#[cfg(test)]
mod mxfp8_tests {
    use super::*;
    #[test]
    fn e8m0_codes_decode_to_exact_powers_of_two() {
        let w = vec![0x38u8; 32 * 4]; // 1.0 everywhere
        let s = mxfp8_scales(&[127, 120, 10, 246], &w, 1, 128).unwrap();
        assert_eq!(s, vec![1.0, 2f32.powi(-7), 2f32.powi(-117), 2f32.powi(119)]);
        // the dequantized weight is exactly the E4M3 value times the scale
        assert_eq!(dequant_fp8(0x38, s[1]), 2f32.powi(-7));
        assert_eq!(dequant_fp8(0xB8 /* -1.0 */, s[0]), -1.0);
    }
    #[test]
    fn zero_code_only_on_all_zero_groups() {
        let mut w = vec![0u8; 64];
        w[32] = 0x80; // -0.0 counts as zero
        let s = mxfp8_scales(&[0, 0], &w, 1, 64).unwrap();
        assert_eq!(s[0], 2f32.powi(-127));
        w[40] = 0x01;
        let e = mxfp8_scales(&[0, 0], &w, 1, 64).unwrap_err();
        assert!(e.contains("scale 1") && e.contains("too small"), "{e}");
    }
    #[test]
    fn bad_codes_and_sizes_refused() {
        let w = vec![0x38u8; 32];
        assert!(mxfp8_scales(&[255], &w, 1, 32).unwrap_err().contains("NaN"));
        assert!(mxfp8_scales(&[247], &w, 1, 32).unwrap_err().contains("too large"));
        assert!(mxfp8_scales(&[9], &w, 1, 32).unwrap_err().contains("too small"));
        assert!(mxfp8_scales(&[127], &w, 1, 33).is_err());
        assert!(mxfp8_scales(&[127, 127], &w, 1, 32).is_err());
    }
}
