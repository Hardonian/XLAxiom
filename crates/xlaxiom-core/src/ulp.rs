// SPDX-License-Identifier: Apache-2.0

//! Bit-exact IEEE-754 ULP distance, signed-zero comparison, and BFloat16 RNE rounding.

#[inline]
fn ordered_i128_f32(value: f32) -> i128 {
    let bits = value.to_bits();
    let mag = (bits & 0x7fff_ffff) as i128;
    if (bits & 0x8000_0000) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
fn ordered_i128_f64(value: f64) -> i128 {
    let bits = value.to_bits();
    let mag = (bits & 0x7fff_ffff_ffff_ffff) as i128;
    if (bits & 0x8000_0000_0000_0000) != 0 {
        -mag
    } else {
        mag
    }
}

/// Bit-exact IEEE-754 `f32` ULP distance.
///
/// - `-0.0` and `+0.0` have distance `0`.
/// - Adjacent subnormals (`0` and `f32::from_bits(1)`) have distance `1`.
/// - Two NaNs (quiet or signaling) have distance `0`.
/// - Exactly one NaN yields `u64::MAX`.
#[must_use]
pub fn ulp_distance_f32(a: f32, b: f32) -> u64 {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => 0,
        (true, false) | (false, true) => u64::MAX,
        (false, false) => {
            let diff = ordered_i128_f32(a).abs_diff(ordered_i128_f32(b));
            u64::try_from(diff).unwrap_or(u64::MAX)
        }
    }
}

/// Bit-exact IEEE-754 `f64` ULP distance using `i128` ordered mapping.
///
/// Uses `i128` so extreme cross-sign comparisons (such as `-f64::MAX` vs `+f64::MAX`)
/// never overflow signed integer bounds.
///
/// - `-0.0` and `+0.0` have distance `0`.
/// - Adjacent subnormals (`0` and `f64::from_bits(1)`) have distance `1`.
/// - Two NaNs (quiet or signaling) have distance `0`.
/// - Exactly one NaN yields `u64::MAX`.
#[must_use]
pub fn ulp_distance_f64(a: f64, b: f64) -> u64 {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => 0,
        (true, false) | (false, true) => u64::MAX,
        (false, false) => {
            let diff = ordered_i128_f64(a).abs_diff(ordered_i128_f64(b));
            u64::try_from(diff).unwrap_or(u64::MAX)
        }
    }
}

/// Returns `true` iff both `a` and `b` are `0.0` with identical sign bits (`+0.0`/`+0.0` or `-0.0`/`-0.0`).
#[must_use]
pub fn same_sign_zero_f32(a: f32, b: f32) -> bool {
    a == 0.0 && b == 0.0 && a.to_bits() == b.to_bits()
}

/// Returns `true` iff `a` and `b` are both NaN or have identical raw IEEE-754 `f32` bit patterns.
#[must_use]
pub fn same_bits_or_both_nan_f32(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || (a.to_bits() == b.to_bits())
}

/// Losslessly widens raw BFloat16 bits (`u16`) to IEEE-754 `f32`.
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Rounds an `f32` value to BFloat16 (`u16`) using IEEE-754 round-to-nearest-even (RNE)
/// with quiet NaN preservation.
#[must_use]
pub fn f32_to_bf16_bits_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::{
        bf16_bits_to_f32, f32_to_bf16_bits_rne, same_bits_or_both_nan_f32, same_sign_zero_f32,
        ulp_distance_f32, ulp_distance_f64,
    };

    #[test]
    fn ulp_f32_edge_cases() {
        assert_eq!(ulp_distance_f32(0.0, -0.0), 0);
        assert_eq!(ulp_distance_f32(f32::from_bits(0), f32::from_bits(1)), 1);
        assert_eq!(ulp_distance_f32(-f32::from_bits(1), f32::from_bits(1)), 2);
        assert_eq!(ulp_distance_f32(1.0, 1.0 + f32::EPSILON), 1);
        assert_eq!(ulp_distance_f32(f32::MAX, f32::INFINITY), 1);
        assert_eq!(ulp_distance_f32(-f32::MAX, f32::NEG_INFINITY), 1);

        let qnan = f32::NAN;
        let snan = f32::from_bits(0x7f80_0001);
        assert!(snan.is_nan());
        assert_eq!(ulp_distance_f32(qnan, snan), 0);
        assert_eq!(ulp_distance_f32(qnan, 0.0), u64::MAX);
        assert_eq!(ulp_distance_f32(0.0, snan), u64::MAX);
        assert_eq!(
            ulp_distance_f32(f32::NEG_INFINITY, f32::INFINITY),
            2 * u64::from(f32::INFINITY.to_bits())
        );
    }

    #[test]
    fn ulp_f64_extreme_range_and_edges() {
        assert_eq!(ulp_distance_f64(0.0, -0.0), 0);
        assert_eq!(ulp_distance_f64(f64::from_bits(0), f64::from_bits(1)), 1);
        assert_eq!(ulp_distance_f64(-f64::from_bits(1), f64::from_bits(1)), 2);
        assert_eq!(ulp_distance_f64(1.0, 1.0 + f64::EPSILON), 1);
        assert_eq!(ulp_distance_f64(f64::MAX, f64::INFINITY), 1);
        assert_eq!(
            ulp_distance_f64(-f64::MAX, f64::MAX),
            2 * f64::MAX.to_bits()
        );
        assert_eq!(
            ulp_distance_f64(f64::NEG_INFINITY, f64::INFINITY),
            2 * f64::INFINITY.to_bits()
        );
        assert_eq!(ulp_distance_f64(f64::NAN, f64::NAN), 0);
        assert_eq!(ulp_distance_f64(f64::NAN, 1.0), u64::MAX);
        assert_eq!(ulp_distance_f64(-1.0, f64::NAN), u64::MAX);
    }

    #[test]
    fn signed_zero_and_bit_predicates() {
        assert!(same_sign_zero_f32(0.0, 0.0));
        assert!(same_sign_zero_f32(-0.0, -0.0));
        assert!(!same_sign_zero_f32(0.0, -0.0));
        assert!(!same_sign_zero_f32(1.0, 1.0));
        assert!(!same_sign_zero_f32(f32::NAN, f32::NAN));

        assert!(!same_bits_or_both_nan_f32(0.0, -0.0));
        assert!(same_bits_or_both_nan_f32(0.0, 0.0));
        assert!(same_bits_or_both_nan_f32(-0.0, -0.0));
        assert!(same_bits_or_both_nan_f32(
            f32::NAN,
            f32::from_bits(0x7f80_0001)
        ));
        assert!(!same_bits_or_both_nan_f32(f32::NAN, 1.0));
    }

    #[test]
    fn bf16_rne_tie_to_even_and_specials() {
        // +0.0 and -0.0
        assert_eq!(f32_to_bf16_bits_rne(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits_rne(-0.0), 0x8000);
        assert_eq!(bf16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(bf16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);

        // Exact tie with even LSB (0x3f80_8000 -> 0x3f80)
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3f80_8000)), 0x3f80);
        // Just above tie with even LSB (0x3f80_8001 -> 0x3f81)
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3f80_8001)), 0x3f81);
        // Exact tie with odd LSB (0x3f81_8000 -> 0x3f82)
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
        // Negative exact tie with odd LSB (0xbf81_8000 -> 0xbf82)
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0xbf81_8000)), 0xbf82);
        // Negative exact tie with even LSB (0xbf80_8000 -> 0xbf80)
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0xbf80_8000)), 0xbf80);

        // Inf and overflow-to-Inf
        assert_eq!(f32_to_bf16_bits_rne(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16_bits_rne(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16_bits_rne(f32::MAX), 0x7f80);

        // Quiet NaN preservation (including signaling NaN whose upper 16 bits lack quiet bit)
        let snan = f32::from_bits(0x7f80_0001);
        let bf16_snan = f32_to_bf16_bits_rne(snan);
        assert_eq!(bf16_snan, 0x7fc0);
        assert!(bf16_bits_to_f32(bf16_snan).is_nan());

        let neg_snan = f32::from_bits(0xff80_0001);
        let bf16_neg_snan = f32_to_bf16_bits_rne(neg_snan);
        assert_eq!(bf16_neg_snan, 0xffc0);
        assert!(bf16_bits_to_f32(bf16_neg_snan).is_nan());
    }
}
