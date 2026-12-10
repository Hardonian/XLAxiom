// SPDX-License-Identifier: Apache-2.0

//! Deterministic SplitMix64 PRNG with IEEE-754 edge-case emission.

/// Deterministic 64-bit SplitMix64 pseudo-random number generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` instance from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next pseudo-random `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` in the half-open unit interval `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        // 24-bit mantissa precision ensures exact spacing of 2^-24 and strictly < 1.0.
        let top24 = (self.next_u64() >> 40) as u32;
        (top24 as f32) / 16_777_216.0_f32
    }

    /// Returns a deterministic `f32` within `[low, high]`.
    ///
    /// If `low > high`, bounds are ordered before sampling; if `low == high`, `low` is returned.
    pub fn next_f32_range(&mut self, low: f32, high: f32) -> f32 {
        if low.is_nan() || high.is_nan() {
            return f32::NAN;
        }
        let (lo, hi) = if low <= high {
            (low, high)
        } else {
            (high, low)
        };
        if lo == hi {
            return lo;
        }
        if !lo.is_finite() || !hi.is_finite() {
            return if (self.next_u64() & 1) == 0 { lo } else { hi };
        }
        let u = f64::from(self.next_f32_unit());
        let lo_f64 = f64::from(lo);
        let hi_f64 = f64::from(hi);
        let val = lo_f64 + u * (hi_f64 - lo_f64);
        (val as f32).clamp(lo, hi)
    }

    /// Emits a deterministic stream mixing critical IEEE-754 edge values and ordinary finite floats.
    ///
    /// Covers `+0.0`, `-0.0`, `f32::from_bits(1)`, `-f32::from_bits(1)`, `±f32::INFINITY`,
    /// quiet `f32::NAN`, `±f32::MIN_POSITIVE`, `±f32::MAX`, `±1.0`, and ordinary values.
    pub fn next_edge_f32(&mut self) -> f32 {
        match self.next_u64() & 0x0f {
            0 => 0.0_f32,
            1 => -0.0_f32,
            2 => f32::from_bits(1),
            3 => -f32::from_bits(1),
            4 => f32::INFINITY,
            5 => f32::NEG_INFINITY,
            6 => f32::NAN,
            7 => f32::MIN_POSITIVE,
            8 => -f32::MIN_POSITIVE,
            9 => 1.0_f32,
            10 => -1.0_f32,
            11 => f32::MAX,
            12 => -f32::MAX,
            _ => self.next_f32_range(-100.0, 100.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn splitmix64_determinism_and_known_first_output() {
        let mut a = SplitMix64::new(0);
        let mut b = SplitMix64::new(0);
        let first = a.next_u64();
        assert_eq!(first, 0xe220_a839_7b1d_cdaf);
        assert_eq!(first, b.next_u64());
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn unit_and_range_bounds() {
        let mut rng = SplitMix64::new(42);
        for _ in 0..1024 {
            let u = rng.next_f32_unit();
            assert!((0.0..1.0).contains(&u), "unit value out of range: {u}");
            let r = rng.next_f32_range(-3.5, 7.25);
            assert!((-3.5..=7.25).contains(&r), "range value out of range: {r}");
        }
        assert_eq!(rng.next_f32_range(5.0, 5.0), 5.0);
        assert!(rng.next_f32_range(f32::NAN, 1.0).is_nan());
        let reversed = rng.next_f32_range(10.0, -5.0);
        assert!((-5.0..=10.0).contains(&reversed));
        let full_finite = rng.next_f32_range(-f32::MAX, f32::MAX);
        assert!(full_finite.is_finite());
        let inf_bound = rng.next_f32_range(0.0, f32::INFINITY);
        assert!(!inf_bound.is_nan());
    }

    #[test]
    fn edge_f32_covers_all_required_classes() {
        let mut rng = SplitMix64::new(1337);
        let mut seen_pos_zero = false;
        let mut seen_neg_zero = false;
        let mut seen_pos_subnormal = false;
        let mut seen_neg_subnormal = false;
        let mut seen_pos_inf = false;
        let mut seen_neg_inf = false;
        let mut seen_qnan = false;
        let mut seen_ordinary = false;

        for _ in 0..512 {
            let v = rng.next_edge_f32();
            let bits = v.to_bits();
            if bits == 0x0000_0000 {
                seen_pos_zero = true;
            } else if bits == 0x8000_0000 {
                seen_neg_zero = true;
            } else if bits == 0x0000_0001 {
                seen_pos_subnormal = true;
            } else if bits == 0x8000_0001 {
                seen_neg_subnormal = true;
            } else if bits == f32::INFINITY.to_bits() {
                seen_pos_inf = true;
            } else if bits == f32::NEG_INFINITY.to_bits() {
                seen_neg_inf = true;
            } else if v.is_nan() && (bits & 0x0040_0000) != 0 {
                seen_qnan = true;
            } else if v.is_finite() && v.abs() > 0.0 && v.abs() < 100.0 && v.abs() != 1.0 {
                seen_ordinary = true;
            }
        }

        assert!(seen_pos_zero);
        assert!(seen_neg_zero);
        assert!(seen_pos_subnormal);
        assert!(seen_neg_subnormal);
        assert!(seen_pos_inf);
        assert!(seen_neg_inf);
        assert!(seen_qnan);
        assert!(seen_ordinary);
    }
}
