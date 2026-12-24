// SPDX-License-Identifier: Apache-2.0

//! Sound FP8 (`E4M3`/`E5M2`), FP16, and subnormal latency-trap symbolic abstract interpreter.
//!
//! Computes sound scalar interval enclosures (`min`, `max`, `may_be_nan`, `may_be_inf`,
//! `may_flush_subnormal`) across StableHLO + OpenXLA Shardy DAGs using outward-rounded `f64`
//! arithmetic so concrete evaluations are strictly contained inside abstract bounds (`0` false
//! negatives). Reports typed overflow, subnormal-flush latency trap, NaN-propagation, and
//! division-by-zero hazards for FP8 E4M3 (`max = 448.0`, `min_normal = 2^-6`), FP8 E5M2
//! (`max = 57344.0`, `min_normal = 2^-14`), and FP16 (`max = 65504.0`, `min_normal = 2^-14`).

use std::collections::BTreeMap;

use xlaxiom_core::{bf16_bits_to_f32, DType};

use crate::error::IrError;
use crate::ir::{
    f16_bits_to_f32, LiteralData, Module, OpKind, ReduceKind, SdyMesh, TensorSharding, ValueId,
};
use crate::verify::verify_module;

/// Target low-precision floating-point format audited for range/subnormal hazards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrecisionFormat {
    /// OCP FP8 E4M3FN (`max_finite = 448.0`, `min_normal = 2^-6`).
    Fp8E4M3,
    /// IEEE-like FP8 E5M2 (`max_finite = 57344.0`, `min_normal = 2^-14`).
    Fp8E5M2,
    /// IEEE-754 binary16 (`max_finite = 65504.0`, `min_normal = 2^-14`).
    Fp16,
}

impl PrecisionFormat {
    /// All supported target precision formats in deterministic order.
    pub const ALL: [Self; 3] = [Self::Fp8E4M3, Self::Fp8E5M2, Self::Fp16];

    /// Canonical lowercase format identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::Fp16 => "fp16",
        }
    }

    /// Maximum finite representable magnitude.
    #[must_use]
    pub const fn max_finite(self) -> f64 {
        match self {
            Self::Fp8E4M3 => 448.0,
            Self::Fp8E5M2 => 57_344.0,
            Self::Fp16 => 65_504.0,
        }
    }

    /// Smallest positive normal magnitude (`2^-6` for E4M3; `2^-14` for E5M2 and FP16).
    #[must_use]
    pub fn min_normal(self) -> f64 {
        match self {
            Self::Fp8E4M3 => 1.0 / 64.0,
            Self::Fp8E5M2 | Self::Fp16 => 1.0 / 16_384.0,
        }
    }
}

/// Category of numerical precision hazard detected by abstract interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HazardKind {
    /// Value magnitude can exceed the target format's `max_finite` or produce `+/-Inf`.
    Overflow,
    /// Non-zero magnitude can enter the target format's subnormal band (`0 < |x| < min_normal`),
    /// risking FTZ underflow or microcode subnormal latency traps.
    SubnormalFlush,
    /// Operation can generate or propagate `NaN` (e.g. `sqrt`/`log` of negative, `0/0`, `inf-inf`).
    NanPropagation,
    /// Division operand interval contains `0.0`.
    DivisionByZero,
}

impl HazardKind {
    /// Canonical lowercase hazard kind identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Overflow => "overflow",
            Self::SubnormalFlush => "subnormal_flush",
            Self::NanPropagation => "nan_propagation",
            Self::DivisionByZero => "division_by_zero",
        }
    }
}

/// Severity classification for a detected [`PrecisionHazard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HazardSeverity {
    /// Potential precision degradation or subnormal latency trap.
    Warning,
    /// Range overflow, `Inf`, `NaN`, or division-by-zero hazard.
    Critical,
}

impl HazardSeverity {
    /// Canonical lowercase severity label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }
}

/// Sound scalar interval enclosure over extended IEEE-754 floating-point values.
///
/// Finite concrete values lie within `[min, max]` whenever `has_finite` (`min <= max`).
/// Special flags `may_be_nan`, `may_be_inf` (with directional tracking), and `may_flush_subnormal`
/// over-approximate non-finite and subnormal outcomes so concrete executions never escape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarInterval {
    /// Sound lower bound on finite values (`f64::INFINITY` if no finite value is reachable).
    pub min: f64,
    /// Sound upper bound on finite values (`f64::NEG_INFINITY` if no finite value is reachable).
    pub max: f64,
    /// `true` if `NaN` is reachable.
    pub may_be_nan: bool,
    /// `true` if `+Inf` or `-Inf` is reachable.
    pub may_be_inf: bool,
    /// `true` if a non-zero value can fall inside the subnormal band (`0 < |x| < min_normal`).
    pub may_flush_subnormal: bool,
    /// Directional `+Inf` reachability for tighter sound transfers.
    pub may_be_pos_inf: bool,
    /// Directional `-Inf` reachability for tighter sound transfers.
    pub may_be_neg_inf: bool,
}

#[inline]
fn f64_next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

#[inline]
fn f64_next_down(x: f64) -> f64 {
    -f64_next_up(-x)
}

impl ScalarInterval {
    /// Constructs a sound bounded finite interval `[lo, hi]` (`lo <= hi`).
    #[must_use]
    pub fn finite(lo: f64, hi: f64) -> Self {
        if lo.is_nan() || hi.is_nan() {
            return Self::top();
        }
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let may_be_neg_inf = a == f64::NEG_INFINITY;
        let may_be_pos_inf = b == f64::INFINITY;
        let min = if a.is_finite() { a } else { -f64::MAX };
        let max = if b.is_finite() { b } else { f64::MAX };
        let mut iv = Self {
            min,
            max,
            may_be_nan: false,
            may_be_inf: may_be_neg_inf || may_be_pos_inf,
            may_flush_subnormal: false,
            may_be_pos_inf,
            may_be_neg_inf,
        };
        iv.may_flush_subnormal = iv.may_be_subnormal_in(PrecisionFormat::Fp8E4M3);
        iv
    }

    /// Constructs the unconstrained top interval `[-MAX, +MAX]` with `NaN`, `Inf`, and subnormals.
    #[must_use]
    pub const fn top() -> Self {
        Self {
            min: -f64::MAX,
            max: f64::MAX,
            may_be_nan: true,
            may_be_inf: true,
            may_flush_subnormal: true,
            may_be_pos_inf: true,
            may_be_neg_inf: true,
        }
    }

    /// Returns `true` if at least one finite real value is included in `[min, max]`.
    #[must_use]
    pub fn has_finite(self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min <= self.max
    }

    /// Returns `true` if `0.0` is contained in `[min, max]`.
    #[must_use]
    pub fn contains_zero(self) -> bool {
        self.has_finite() && self.min <= 0.0 && self.max >= 0.0
    }

    /// Returns `true` if `v` (finite, `Inf`, or `NaN`) is soundly enclosed by `self`.
    #[must_use]
    pub fn contains_f64(self, v: f64) -> bool {
        if v.is_nan() {
            return self.may_be_nan;
        }
        if v.is_infinite() {
            return if v.is_sign_positive() {
                self.may_be_pos_inf || self.may_be_inf
            } else {
                self.may_be_neg_inf || self.may_be_inf
            };
        }
        self.has_finite() && v >= self.min && v <= self.max
    }

    /// Returns `true` if a non-zero value inside `self` can lie strictly below `format.min_normal()`.
    #[must_use]
    pub fn may_be_subnormal_in(self, format: PrecisionFormat) -> bool {
        if !self.has_finite() {
            return false;
        }
        let min_norm = format.min_normal();
        if self.min == 0.0 && self.max == 0.0 {
            return false;
        }
        if self.min <= 0.0 && self.max >= 0.0 {
            // Spans zero with non-zero extent => arbitrarily small non-zero values exist.
            return true;
        }
        let min_abs = self.min.abs().min(self.max.abs());
        min_abs > 0.0 && min_abs < min_norm
    }

    /// Returns `true` if `self` can overflow `format.max_finite()` or produce `+/-Inf`.
    #[must_use]
    pub fn may_overflow_in(self, format: PrecisionFormat) -> bool {
        if self.may_be_inf || self.may_be_pos_inf || self.may_be_neg_inf {
            return true;
        }
        if !self.has_finite() {
            return false;
        }
        let limit = format.max_finite();
        self.min.abs() > limit || self.max.abs() > limit
    }

    /// Constructs an exact sound enclosure for a constant [`LiteralData`] tensor.
    #[must_use]
    pub fn from_literal(lit: &LiteralData) -> Self {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut nan = false;
        let mut pos_inf = false;
        let mut neg_inf = false;
        let mut sub_e4m3 = false;
        let e4m3_min_norm = PrecisionFormat::Fp8E4M3.min_normal();

        let mut push = |v: f64| {
            if v.is_nan() {
                nan = true;
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    pos_inf = true;
                } else {
                    neg_inf = true;
                }
            } else {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                let mag = v.abs();
                if mag > 0.0 && mag < e4m3_min_norm {
                    sub_e4m3 = true;
                }
            }
        };

        match lit {
            LiteralData::F16(vals) => {
                for &b in vals {
                    push(f64::from(f16_bits_to_f32(b)));
                }
            }
            LiteralData::BF16(vals) => {
                for &b in vals {
                    push(f64::from(bf16_bits_to_f32(b)));
                }
            }
            LiteralData::F32(vals) => {
                for &b in vals {
                    push(f64::from(f32::from_bits(b)));
                }
            }
            LiteralData::F64(vals) => {
                for &b in vals {
                    push(f64::from_bits(b));
                }
            }
            LiteralData::I32(vals) => {
                for &v in vals {
                    push(f64::from(v));
                }
            }
            LiteralData::I64(vals) => {
                for &v in vals {
                    push(v as f64);
                }
            }
            LiteralData::Bool(vals) => {
                for &b in vals {
                    push(if b == 0 { 0.0 } else { 1.0 });
                }
            }
        }

        Self {
            min: lo,
            max: hi,
            may_be_nan: nan,
            may_be_inf: pos_inf || neg_inf,
            may_flush_subnormal: sub_e4m3,
            may_be_pos_inf: pos_inf,
            may_be_neg_inf: neg_inf,
        }
    }

    fn finalize(
        lo: f64,
        hi: f64,
        may_be_nan: bool,
        mut may_be_pos_inf: bool,
        mut may_be_neg_inf: bool,
    ) -> Self {
        let mut min = lo;
        let mut max = hi;
        if min == f64::NEG_INFINITY {
            may_be_neg_inf = true;
            min = -f64::MAX;
        }
        if max == f64::INFINITY {
            may_be_pos_inf = true;
            max = f64::MAX;
        }
        if min.is_nan() || max.is_nan() {
            return Self::top();
        }
        let mut iv = Self {
            min,
            max,
            may_be_nan,
            may_be_inf: may_be_pos_inf || may_be_neg_inf,
            may_flush_subnormal: false,
            may_be_pos_inf,
            may_be_neg_inf,
        };
        iv.may_flush_subnormal = iv.may_be_subnormal_in(PrecisionFormat::Fp8E4M3);
        iv
    }

    fn widen_for_dtype(self, dtype: DType) -> Self {
        if !self.has_finite() {
            return self;
        }
        let (rel_eps, min_sub, max_val) = match dtype {
            DType::F16 => (2.0_f64.powi(-9), 2.0_f64.powi(-24), 65_504.0),
            DType::BF16 => (2.0_f64.powi(-6), 2.0_f64.powi(-133), f64::from(f32::MAX)),
            DType::F32 => (2.0_f64.powi(-22), 2.0_f64.powi(-149), f64::from(f32::MAX)),
            DType::F64 => (2.0_f64.powi(-50), f64::from_bits(1), f64::MAX),
            DType::I32 | DType::I64 | DType::Bool => return self,
        };

        let pad_lo = (self.min.abs() * rel_eps).max(min_sub);
        let pad_hi = (self.max.abs() * rel_eps).max(min_sub);
        let mut lo = if self.min == 0.0 && self.max == 0.0 {
            0.0
        } else {
            f64_next_down(self.min - pad_lo)
        };
        let mut hi = if self.min == 0.0 && self.max == 0.0 {
            0.0
        } else {
            f64_next_up(self.max + pad_hi)
        };

        let mut pos_inf = self.may_be_pos_inf;
        let mut neg_inf = self.may_be_neg_inf;
        if hi > max_val {
            pos_inf = true;
            hi = max_val;
        }
        if lo < -max_val {
            neg_inf = true;
            lo = -max_val;
        }
        if lo > hi {
            // Only infinity reachable after overflow clamp.
            lo = f64::INFINITY;
            hi = f64::NEG_INFINITY;
        }
        Self::finalize(lo, hi, self.may_be_nan, pos_inf, neg_inf)
    }

    fn join(self, other: Self) -> Self {
        let (lo, hi) = match (self.has_finite(), other.has_finite()) {
            (true, true) => (self.min.min(other.min), self.max.max(other.max)),
            (true, false) => (self.min, self.max),
            (false, true) => (other.min, other.max),
            (false, false) => (f64::INFINITY, f64::NEG_INFINITY),
        };
        Self::finalize(
            lo,
            hi,
            self.may_be_nan || other.may_be_nan,
            self.may_be_pos_inf || other.may_be_pos_inf,
            self.may_be_neg_inf || other.may_be_neg_inf,
        )
    }
}

/// One typed precision hazard discovered on a StableHLO/Shardy SSA value.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionHazard {
    /// SSA value identifier where the hazard occurs.
    pub value_id: ValueId,
    /// StableHLO/Shardy operation mnemonic (or `"input"`).
    pub op_name: String,
    /// Target precision format affected (`fp8_e4m3`, `fp8_e5m2`, or `fp16`).
    pub format: PrecisionFormat,
    /// Hazard classification (`overflow`, `subnormal_flush`, `nan_propagation`, `division_by_zero`).
    pub kind: HazardKind,
    /// Hazard severity (`warning` or `critical`).
    pub severity: HazardSeverity,
    /// Sound abstract interval at `value_id`.
    pub interval: ScalarInterval,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Complete sound abstract-interpretation audit report for a [`Module`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionAuditReport {
    /// Sound abstract intervals computed for every SSA value (`inputs` + `ops`).
    pub intervals: BTreeMap<ValueId, ScalarInterval>,
    /// Deterministic list of detected precision hazards across all audited formats.
    pub hazards: Vec<PrecisionHazard>,
    /// Total number of hazards reported.
    pub total_hazards: usize,
    /// Number of critical hazards (`overflow`, `nan_propagation`, `division_by_zero`).
    pub critical_hazards: usize,
    /// Number of warning hazards (`subnormal_flush`).
    pub warning_hazards: usize,
}

fn abs_interval(x: ScalarInterval) -> ScalarInterval {
    let (lo, hi) = if x.has_finite() {
        let lo = if x.min <= 0.0 && x.max >= 0.0 {
            0.0
        } else {
            x.min.abs().min(x.max.abs())
        };
        let hi = x.min.abs().max(x.max.abs());
        (lo, hi)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(
        lo,
        hi,
        x.may_be_nan,
        x.may_be_pos_inf || x.may_be_neg_inf,
        false,
    )
}

fn negate_interval(x: ScalarInterval) -> ScalarInterval {
    let (lo, hi) = if x.has_finite() {
        (-x.max, -x.min)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, x.may_be_nan, x.may_be_neg_inf, x.may_be_pos_inf)
}

fn sqrt_interval(x: ScalarInterval) -> ScalarInterval {
    let mut nan = x.may_be_nan || x.may_be_neg_inf;
    let (lo, hi) = if x.has_finite() {
        if x.min < 0.0 {
            nan = true;
        }
        if x.max >= 0.0 {
            let a = x.min.max(0.0);
            let lo = if a == 0.0 {
                0.0
            } else {
                f64_next_down(a.sqrt())
            };
            let hi = f64_next_up(x.max.sqrt());
            (lo, hi)
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        }
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, x.may_be_pos_inf, false)
}

fn exp_interval(x: ScalarInterval) -> ScalarInterval {
    let mut pos_inf = x.may_be_pos_inf;
    let (mut lo, mut hi) = if x.has_finite() {
        let raw_lo = x.min.exp();
        let raw_hi = x.max.exp();
        let lo = if raw_lo == 0.0 {
            0.0
        } else {
            f64_next_down(raw_lo)
        };
        let hi = if raw_hi.is_infinite() {
            pos_inf = true;
            f64::MAX
        } else {
            f64_next_up(raw_hi)
        };
        (lo, hi)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    if x.may_be_neg_inf {
        if lo > 0.0 {
            lo = 0.0;
        }
        if hi < 0.0 {
            hi = 0.0;
        }
    }
    ScalarInterval::finalize(lo, hi, x.may_be_nan, pos_inf, false)
}

fn log_interval(x: ScalarInterval) -> ScalarInterval {
    let mut nan = x.may_be_nan || x.may_be_neg_inf;
    let mut neg_inf = false;
    let (lo, hi) = if x.has_finite() {
        if x.min < 0.0 {
            nan = true;
        }
        if x.min <= 0.0 && x.max >= 0.0 {
            neg_inf = true;
        }
        if x.max > 0.0 {
            let lo = if x.min > 0.0 {
                f64_next_down(x.min.ln())
            } else {
                neg_inf = true;
                -f64::MAX
            };
            let hi = f64_next_up(x.max.ln());
            (lo, hi)
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        }
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, x.may_be_pos_inf, neg_inf)
}

fn trig_unit_interval(x: ScalarInterval) -> ScalarInterval {
    let nan = x.may_be_nan || x.may_be_inf;
    let (lo, hi) = if x.has_finite() {
        (-1.0, 1.0)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, false, false)
}

fn tanh_interval(x: ScalarInterval) -> ScalarInterval {
    let (mut lo, mut hi) = if x.has_finite() {
        (
            f64_next_down(x.min.tanh()).max(-1.0),
            f64_next_up(x.max.tanh()).min(1.0),
        )
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    if x.may_be_neg_inf {
        lo = lo.min(-1.0);
        if hi < -1.0 {
            hi = -1.0;
        }
    }
    if x.may_be_pos_inf {
        hi = hi.max(1.0);
        if lo > 1.0 {
            lo = 1.0;
        }
    }
    ScalarInterval::finalize(lo, hi, x.may_be_nan, false, false)
}

fn add_interval(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval {
    let nan = a.may_be_nan
        || b.may_be_nan
        || (a.may_be_pos_inf && b.may_be_neg_inf)
        || (a.may_be_neg_inf && b.may_be_pos_inf);
    let mut pos_inf = a.may_be_pos_inf || b.may_be_pos_inf;
    let mut neg_inf = a.may_be_neg_inf || b.may_be_neg_inf;
    let (lo, hi) = if a.has_finite() && b.has_finite() {
        let raw_lo = a.min + b.min;
        let raw_hi = a.max + b.max;
        let lo = if raw_lo.is_infinite() {
            neg_inf = true;
            -f64::MAX
        } else {
            f64_next_down(raw_lo)
        };
        let hi = if raw_hi.is_infinite() {
            pos_inf = true;
            f64::MAX
        } else {
            f64_next_up(raw_hi)
        };
        (lo, hi)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf)
}

fn mul_interval(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval {
    let mut nan = a.may_be_nan || b.may_be_nan;
    let mut pos_inf = false;
    let mut neg_inf = false;

    if (a.may_be_inf && b.contains_zero()) || (b.may_be_inf && a.contains_zero()) {
        nan = true;
    }

    let a_has_pos = (a.has_finite() && a.max > 0.0) || a.may_be_pos_inf;
    let a_has_neg = (a.has_finite() && a.min < 0.0) || a.may_be_neg_inf;
    let b_has_pos = (b.has_finite() && b.max > 0.0) || b.may_be_pos_inf;
    let b_has_neg = (b.has_finite() && b.min < 0.0) || b.may_be_neg_inf;

    if a.may_be_pos_inf {
        pos_inf |= b_has_pos;
        neg_inf |= b_has_neg;
    }
    if a.may_be_neg_inf {
        neg_inf |= b_has_pos;
        pos_inf |= b_has_neg;
    }
    if b.may_be_pos_inf {
        pos_inf |= a_has_pos;
        neg_inf |= a_has_neg;
    }
    if b.may_be_neg_inf {
        neg_inf |= a_has_pos;
        pos_inf |= a_has_neg;
    }

    let (lo, hi) = if a.has_finite() && b.has_finite() {
        let corners = [a.min * b.min, a.min * b.max, a.max * b.min, a.max * b.max];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for c in corners {
            if c.is_nan() {
                nan = true;
            } else if c == f64::INFINITY {
                pos_inf = true;
                hi = f64::MAX;
            } else if c == f64::NEG_INFINITY {
                neg_inf = true;
                lo = -f64::MAX;
            } else {
                lo = lo.min(f64_next_down(c));
                hi = hi.max(f64_next_up(c));
            }
        }
        (lo, hi)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };

    ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf)
}

fn div_interval(a: ScalarInterval, b: ScalarInterval) -> (ScalarInterval, bool) {
    let div_by_zero = b.contains_zero();
    let mut nan = a.may_be_nan || b.may_be_nan || (a.may_be_inf && b.may_be_inf);
    let mut pos_inf = false;
    let mut neg_inf = false;

    if div_by_zero {
        if a.contains_zero() {
            nan = true;
        }
        let a_nonzero = (a.has_finite() && (a.min < 0.0 || a.max > 0.0)) || a.may_be_inf;
        if a_nonzero {
            pos_inf = true;
            neg_inf = true;
        }
        // Soundly unbounded finite range when divisor can approach 0 from either or one side.
        let (lo, hi) = if a.has_finite() && b.has_finite() {
            if b.min == 0.0 && b.max == 0.0 {
                (f64::INFINITY, f64::NEG_INFINITY)
            } else {
                (-f64::MAX, f64::MAX)
            }
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        };
        return (
            ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf),
            true,
        );
    }

    let b_pos = (b.has_finite() && b.max > 0.0) || b.may_be_pos_inf;
    let b_neg = (b.has_finite() && b.min < 0.0) || b.may_be_neg_inf;
    if a.may_be_pos_inf {
        pos_inf |= b_pos;
        neg_inf |= b_neg;
    }
    if a.may_be_neg_inf {
        neg_inf |= b_pos;
        pos_inf |= b_neg;
    }

    let (mut lo, mut hi) = if a.has_finite() && b.has_finite() {
        let corners = [a.min / b.min, a.min / b.max, a.max / b.min, a.max / b.max];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for c in corners {
            if c.is_nan() {
                nan = true;
            } else if c == f64::INFINITY {
                pos_inf = true;
                hi = f64::MAX;
            } else if c == f64::NEG_INFINITY {
                neg_inf = true;
                lo = -f64::MAX;
            } else {
                lo = lo.min(f64_next_down(c));
                hi = hi.max(f64_next_up(c));
            }
        }
        (lo, hi)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };

    if a.has_finite() && b.may_be_inf {
        // Finite / (+/-Inf) == +/-0.0
        lo = lo.min(0.0);
        hi = hi.max(0.0);
    }

    (
        ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf),
        false,
    )
}

fn max_interval(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval {
    let nan = a.may_be_nan || b.may_be_nan;
    let pos_inf = a.may_be_pos_inf || b.may_be_pos_inf;
    let neg_inf = a.may_be_neg_inf && b.may_be_neg_inf;
    let (lo, hi) = if a.has_finite() && b.has_finite() {
        (a.min.max(b.min), a.max.max(b.max))
    } else if a.has_finite() && b.may_be_neg_inf {
        (a.min, a.max)
    } else if b.has_finite() && a.may_be_neg_inf {
        (b.min, b.max)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf)
}

fn min_interval(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval {
    let nan = a.may_be_nan || b.may_be_nan;
    let neg_inf = a.may_be_neg_inf || b.may_be_neg_inf;
    let pos_inf = a.may_be_pos_inf && b.may_be_pos_inf;
    let (lo, hi) = if a.has_finite() && b.has_finite() {
        (a.min.min(b.min), a.max.min(b.max))
    } else if a.has_finite() && b.may_be_pos_inf {
        (a.min, a.max)
    } else if b.has_finite() && a.may_be_pos_inf {
        (b.min, b.max)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf)
}

fn sum_n_copies(item: ScalarInterval, count: usize) -> ScalarInterval {
    if count <= 1 {
        return item;
    }
    let k = count as f64;
    let nan = item.may_be_nan || (item.may_be_pos_inf && item.may_be_neg_inf);
    let mut pos_inf = item.may_be_pos_inf;
    let mut neg_inf = item.may_be_neg_inf;
    let (lo, hi) = if item.has_finite() {
        let raw_lo = item.min * k;
        let raw_hi = item.max * k;
        let lo = if raw_lo.is_infinite() {
            neg_inf = true;
            -f64::MAX
        } else {
            f64_next_down(raw_lo)
        };
        let hi = if raw_hi.is_infinite() {
            pos_inf = true;
            f64::MAX
        } else {
            f64_next_up(raw_hi)
        };
        (lo, hi)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    ScalarInterval::finalize(lo, hi, nan, pos_inf, neg_inf)
}

fn prod_n_copies(item: ScalarInterval, count: usize) -> ScalarInterval {
    if count <= 1 {
        return item;
    }
    let mut acc = item;
    let mut base = item;
    let mut rem = count - 1;
    while rem > 0 {
        if rem & 1 == 1 {
            acc = mul_interval(acc, base);
        }
        rem >>= 1;
        if rem > 0 {
            base = mul_interval(base, base);
        }
    }
    acc
}

fn record_hazards_for_value(
    value_id: ValueId,
    op_name: &str,
    dtype: DType,
    iv: ScalarInterval,
    div_by_zero: bool,
    formats: &[PrecisionFormat],
    hazards: &mut Vec<PrecisionHazard>,
) {
    if !dtype.is_float() {
        return;
    }
    for &fmt in formats {
        if div_by_zero {
            hazards.push(PrecisionHazard {
                value_id,
                op_name: op_name.to_string(),
                format: fmt,
                kind: HazardKind::DivisionByZero,
                severity: HazardSeverity::Critical,
                interval: iv,
                message: format!(
                    "{value_id} ({op_name}) divisor interval contains 0.0 in {}",
                    fmt.name()
                ),
            });
        }
        if iv.may_be_nan {
            hazards.push(PrecisionHazard {
                value_id,
                op_name: op_name.to_string(),
                format: fmt,
                kind: HazardKind::NanPropagation,
                severity: HazardSeverity::Critical,
                interval: iv,
                message: format!(
                    "{value_id} ({op_name}) may produce or propagate NaN in {}",
                    fmt.name()
                ),
            });
        }
        if iv.may_overflow_in(fmt) {
            hazards.push(PrecisionHazard {
                value_id,
                op_name: op_name.to_string(),
                format: fmt,
                kind: HazardKind::Overflow,
                severity: HazardSeverity::Critical,
                interval: iv,
                message: format!(
                    "{value_id} ({op_name}) range [{}, {}] (inf={}) exceeds {} max_finite={}",
                    iv.min,
                    iv.max,
                    iv.may_be_inf,
                    fmt.name(),
                    fmt.max_finite()
                ),
            });
        }
        if iv.may_be_subnormal_in(fmt) {
            hazards.push(PrecisionHazard {
                value_id,
                op_name: op_name.to_string(),
                format: fmt,
                kind: HazardKind::SubnormalFlush,
                severity: HazardSeverity::Warning,
                interval: iv,
                message: format!(
                    "{value_id} ({op_name}) range [{}, {}] intersects {} subnormal band (0 < |x| < {})",
                    iv.min,
                    iv.max,
                    fmt.name(),
                    fmt.min_normal()
                ),
            });
        }
    }
}

/// Runs sound FP8 (`E4M3`/`E5M2`) and FP16 interval abstract interpretation over `module`.
///
/// Any module input not present in `input_intervals` defaults to `ScalarInterval::finite(-1.0, 1.0)`.
pub fn analyze_module_precision(
    module: &Module,
    input_intervals: &BTreeMap<ValueId, ScalarInterval>,
    formats: &[PrecisionFormat],
) -> Result<PrecisionAuditReport, IrError> {
    verify_module(module)?;
    let audited_formats: &[PrecisionFormat] = if formats.is_empty() {
        &PrecisionFormat::ALL
    } else {
        formats
    };

    let meshes: BTreeMap<&str, &SdyMesh> =
        module.meshes.iter().map(|m| (m.name.as_str(), m)).collect();
    let mut env: BTreeMap<ValueId, ScalarInterval> = BTreeMap::new();
    let mut shardings: BTreeMap<ValueId, Option<&TensorSharding>> = BTreeMap::new();
    let mut hazards = Vec::new();

    for arg in &module.inputs {
        let raw_in = input_intervals
            .get(&arg.id)
            .copied()
            .unwrap_or_else(|| ScalarInterval::finite(-1.0, 1.0));
        let iv = raw_in.join(raw_in.widen_for_dtype(arg.ty.dtype));
        env.insert(arg.id, iv);
        shardings.insert(arg.id, arg.sharding.as_ref());
    }

    for op in &module.ops {
        let mut div_by_zero = false;
        let raw_iv = match &op.op {
            OpKind::Constant { value } => ScalarInterval::from_literal(value),
            OpKind::Abs { input } => abs_interval(env[input]),
            OpKind::Negate { input } => negate_interval(env[input]),
            OpKind::Sqrt { input } => sqrt_interval(env[input]),
            OpKind::Exponential { input } => exp_interval(env[input]),
            OpKind::Log { input } => log_interval(env[input]),
            OpKind::Sine { input } | OpKind::Cosine { input } => trig_unit_interval(env[input]),
            OpKind::Tanh { input } => tanh_interval(env[input]),
            OpKind::Convert { input } => env[input],
            OpKind::Add { lhs, rhs } => add_interval(env[lhs], env[rhs]),
            OpKind::Subtract { lhs, rhs } => add_interval(env[lhs], negate_interval(env[rhs])),
            OpKind::Multiply { lhs, rhs } => mul_interval(env[lhs], env[rhs]),
            OpKind::Divide { lhs, rhs } => {
                let (iv, dz) = div_interval(env[lhs], env[rhs]);
                div_by_zero = dz;
                iv
            }
            OpKind::Maximum { lhs, rhs } => max_interval(env[lhs], env[rhs]),
            OpKind::Minimum { lhs, rhs } => min_interval(env[lhs], env[rhs]),
            OpKind::BroadcastInDim { input, .. }
            | OpKind::Reshape { input }
            | OpKind::Transpose { input, .. }
            | OpKind::SdyShardingConstraint { input, .. }
            | OpKind::SdyReshard { input, .. }
            | OpKind::SdyAllGather { input, .. } => env[input],
            OpKind::DotGeneral {
                lhs,
                rhs,
                lhs_contracting_dims,
                ..
            } => {
                let lhs_ty = module.type_of(*lhs).expect("verified lhs");
                let mut k_total: usize = 1;
                for &lc in lhs_contracting_dims {
                    k_total = k_total.saturating_mul(lhs_ty.dims()[lc]);
                }
                let term = mul_interval(env[lhs], env[rhs]);
                sum_n_copies(term, k_total)
            }
            OpKind::Reduce {
                input,
                dimensions,
                kind,
            } => {
                let in_ty = module.type_of(*input).expect("verified reduce input");
                let mut r_total: usize = 1;
                for &d in dimensions {
                    r_total = r_total.saturating_mul(in_ty.dims()[d]);
                }
                let x = env[input];
                match kind {
                    ReduceKind::Add => sum_n_copies(x, r_total),
                    ReduceKind::Multiply => prod_n_copies(x, r_total),
                    ReduceKind::Maximum | ReduceKind::Minimum => x,
                }
            }
            OpKind::SdyAllReduce { input, axes, kind }
            | OpKind::SdyReduceScatter {
                input, axes, kind, ..
            } => {
                let in_iv = env[input];
                let in_sh = shardings.get(input).copied().flatten();
                let unreduced = in_sh.map_or(&[][..], |s| s.unreduced_axes.as_slice());
                let mesh_name = op
                    .sharding
                    .as_ref()
                    .map(|s| s.mesh_name.as_str())
                    .or_else(|| in_sh.map(|s| s.mesh_name.as_str()));
                let mut extra_factor = 1usize;
                if let Some(mname) = mesh_name {
                    if let Some(mesh) = meshes.get(mname) {
                        for ax in axes {
                            if !unreduced.contains(ax) {
                                if let Some(sz) = mesh.axis_size(ax) {
                                    extra_factor = extra_factor.saturating_mul(sz);
                                }
                            }
                        }
                    }
                }
                match kind {
                    ReduceKind::Add => sum_n_copies(in_iv, extra_factor),
                    ReduceKind::Multiply => prod_n_copies(in_iv, extra_factor),
                    ReduceKind::Maximum | ReduceKind::Minimum => in_iv,
                }
            }
        };

        let bounded_iv = raw_iv.widen_for_dtype(op.ty.dtype);
        let final_iv = if matches!(op.op, OpKind::Constant { .. }) {
            raw_iv
        } else {
            raw_iv.join(bounded_iv)
        };
        env.insert(op.result, final_iv);
        shardings.insert(op.result, op.sharding.as_ref());

        record_hazards_for_value(
            op.result,
            op.op.mnemonic(),
            op.ty.dtype,
            final_iv,
            div_by_zero,
            audited_formats,
            &mut hazards,
        );
    }

    let critical_hazards = hazards
        .iter()
        .filter(|h| h.severity == HazardSeverity::Critical)
        .count();
    let warning_hazards = hazards.len().saturating_sub(critical_hazards);
    let total_hazards = hazards.len();

    Ok(PrecisionAuditReport {
        intervals: env,
        hazards,
        total_hazards,
        critical_hazards,
        warning_hazards,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use xlaxiom_core::{DType, SplitMix64};

    use super::{analyze_module_precision, HazardKind, PrecisionFormat, ScalarInterval};
    use crate::interp::{eval_reference, TensorValue};
    use crate::ir::{LiteralData, ModuleBuilder, OpKind, TensorType, ValueId};

    #[test]
    fn fp8_e4m3_e5m2_and_fp16_overflow_subnormal_nan_and_divzero_hazards() {
        let mut b = ModuleBuilder::new("precision_hazards_probe");
        let ty = TensorType::from_dims(vec![4], DType::F32).unwrap();
        let x = b.add_input(ty.clone(), None);
        let scale = b.add_op(
            OpKind::Constant {
                value: LiteralData::from_f32_slice(&[500.0; 4]),
            },
            ty.clone(),
            None,
        );
        let scaled = b.add_op(OpKind::Multiply { lhs: x, rhs: scale }, ty.clone(), None);
        let bad_sqrt = b.add_op(OpKind::Sqrt { input: x }, ty.clone(), None);
        let div_zero = b.add_op(OpKind::Divide { lhs: scale, rhs: x }, ty, None);
        let module = b.finish(vec![scaled, bad_sqrt, div_zero]);

        let mut inputs = BTreeMap::new();
        inputs.insert(x, ScalarInterval::finite(-1.0, 1.0));
        let report = analyze_module_precision(&module, &inputs, &PrecisionFormat::ALL).unwrap();

        // `scaled` in [-500, 500] overflows FP8 E4M3 (max 448) but NOT FP8 E5M2 (57344) or FP16 (65504).
        assert!(report.hazards.iter().any(|h| {
            h.value_id == scaled
                && h.format == PrecisionFormat::Fp8E4M3
                && h.kind == HazardKind::Overflow
        }));
        assert!(!report.hazards.iter().any(|h| {
            h.value_id == scaled
                && h.format == PrecisionFormat::Fp8E5M2
                && h.kind == HazardKind::Overflow
        }));
        // `scaled` spans 0 so subnormal flush warning fires on all formats.
        assert!(report.hazards.iter().any(|h| {
            h.value_id == scaled
                && h.format == PrecisionFormat::Fp8E4M3
                && h.kind == HazardKind::SubnormalFlush
        }));
        // `bad_sqrt` on [-1, 1] triggers NaN propagation.
        assert!(report
            .hazards
            .iter()
            .any(|h| { h.value_id == bad_sqrt && h.kind == HazardKind::NanPropagation }));
        // `div_zero` with x in [-1, 1] triggers DivisionByZero and Overflow.
        assert!(report
            .hazards
            .iter()
            .any(|h| { h.value_id == div_zero && h.kind == HazardKind::DivisionByZero }));
    }

    #[test]
    fn subnormal_band_distinguishes_exact_zero_and_normal_bands() {
        // Exact [2.0, 4.0] cannot hit FP8 E4M3 subnormal band (min_normal = 2^-6).
        let normal = ScalarInterval::finite(2.0, 4.0);
        assert!(!normal.may_be_subnormal_in(PrecisionFormat::Fp8E4M3));
        assert!(!normal.may_be_subnormal_in(PrecisionFormat::Fp8E5M2));
        assert!(!normal.may_overflow_in(PrecisionFormat::Fp8E4M3));

        // Exact [0.0, 0.0] is zero, not subnormal.
        let exact_zero = ScalarInterval::finite(0.0, 0.0);
        assert!(!exact_zero.may_be_subnormal_in(PrecisionFormat::Fp8E4M3));

        // [0.001, 0.01] is strictly inside FP8 E4M3 subnormal band (< 0.015625),
        // but above FP8 E5M2 / FP16 min_normal (2^-14 ~= 6.1e-5).
        let e4m3_sub = ScalarInterval::finite(0.001, 0.01);
        assert!(e4m3_sub.may_be_subnormal_in(PrecisionFormat::Fp8E4M3));
        assert!(!e4m3_sub.may_be_subnormal_in(PrecisionFormat::Fp8E5M2));
        assert!(!e4m3_sub.may_be_subnormal_in(PrecisionFormat::Fp16));
    }

    #[test]
    fn zero_false_negatives_across_1200_randomized_concrete_vs_abstract_evals() {
        let mut rng = SplitMix64::new(0xA857_3400_584C_4178);

        for case in 0..1200usize {
            let mut b = ModuleBuilder::new(format!("abs_sound_{case}"));
            let ty = TensorType::from_dims(vec![4], DType::F32).unwrap();
            let x = b.add_input(ty.clone(), None);
            let y = b.add_input(ty.clone(), None);

            let rand_bound = |r: &mut SplitMix64| -> (f64, f64) {
                let u1 = (r.next_u64() as f64) / (u64::MAX as f64);
                let u2 = (r.next_u64() as f64) / (u64::MAX as f64);
                let a = (u1 * 16.0) - 8.0;
                let c = (u2 * 16.0) - 8.0;
                if a <= c {
                    (a, c)
                } else {
                    (c, a)
                }
            };
            let (x_lo, x_hi) = rand_bound(&mut rng);
            let (y_lo, y_hi) = rand_bound(&mut rng);

            let mut vals: Vec<ValueId> = vec![x, y];
            let depth = 3 + (rng.next_u64() as usize % 6);
            for _ in 0..depth {
                let lhs = vals[rng.next_u64() as usize % vals.len()];
                let rhs = vals[rng.next_u64() as usize % vals.len()];
                let op = match rng.next_u64() % 13 {
                    0 => OpKind::Add { lhs, rhs },
                    1 => OpKind::Subtract { lhs, rhs },
                    2 => OpKind::Multiply { lhs, rhs },
                    3 => OpKind::Divide { lhs, rhs },
                    4 => OpKind::Maximum { lhs, rhs },
                    5 => OpKind::Minimum { lhs, rhs },
                    6 => OpKind::Abs { input: lhs },
                    7 => OpKind::Negate { input: lhs },
                    8 => OpKind::Sqrt { input: lhs },
                    9 => OpKind::Exponential { input: lhs },
                    10 => OpKind::Log { input: lhs },
                    11 => OpKind::Sine { input: lhs },
                    _ => OpKind::Tanh { input: lhs },
                };
                let res = b.add_op(op, ty.clone(), None);
                vals.push(res);
            }
            let out_id = *vals.last().unwrap();
            let module = b.finish(vec![out_id]);

            let mut input_ivs = BTreeMap::new();
            input_ivs.insert(x, ScalarInterval::finite(x_lo, x_hi));
            input_ivs.insert(y, ScalarInterval::finite(y_lo, y_hi));

            let report = analyze_module_precision(&module, &input_ivs, &PrecisionFormat::ALL)
                .expect("abstract interp must succeed");
            let out_iv = report.intervals[&out_id];

            // Sample concrete endpoints + interior points inside [lo, hi] and verify strict containment.
            let sample_4 = |r: &mut SplitMix64, lo: f64, hi: f64| -> Vec<f32> {
                let mut v = vec![lo as f32, hi as f32];
                for _ in 0..2 {
                    let t = (r.next_u64() as f64) / (u64::MAX as f64);
                    v.push((lo + t * (hi - lo)) as f32);
                }
                v
            };
            let x_vals = sample_4(&mut rng, x_lo, x_hi);
            let y_vals = sample_4(&mut rng, y_lo, y_hi);
            let concrete_inputs = [
                TensorValue::from_f32(vec![4], x_vals).unwrap(),
                TensorValue::from_f32(vec![4], y_vals).unwrap(),
            ];
            let concrete_outs = eval_reference(&module, &concrete_inputs).unwrap();
            let bits = concrete_outs[0].as_f32_bits().unwrap();
            for &b32 in bits {
                let fv = f64::from(f32::from_bits(b32));
                assert!(
                    out_iv.contains_f64(fv),
                    "SOUNDNESS VIOLATION (false negative) in case {case}: concrete {fv:?} escaped abstract interval {out_iv:?}"
                );
            }
        }
    }
}
