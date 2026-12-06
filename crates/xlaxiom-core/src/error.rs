// SPDX-License-Identifier: Apache-2.0

//! Error types for `xlaxiom-core`.

use core::fmt;

/// Errors returned by `xlaxiom-core` validation, arithmetic, and decoding primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// A tensor shape contained a zero-sized dimension at the given axis.
    ZeroDimension {
        /// Zero-based axis index containing `0`.
        axis: usize,
    },
    /// Computing the total element count of a shape overflowed `usize`.
    ShapeOverflow,
    /// Computing the total byte length of a tensor overflowed `usize`.
    ByteLengthOverflow,
    /// Two shapes cannot be broadcast together under NumPy/XLA rules.
    IncompatibleBroadcast {
        /// Left dimension size at the mismatched right-aligned axis.
        left: usize,
        /// Right dimension size at the mismatched right-aligned axis.
        right: usize,
        /// Zero-based axis offset measured from the trailing dimension.
        axis_from_right: usize,
    },
    /// Unknown or unsupported MLIR dtype mnemonic.
    UnknownDType,
    /// Hex string length did not match the expected 64 characters for a 32-byte digest.
    InvalidHexLength {
        /// Expected string length in bytes.
        expected: usize,
        /// Observed string length in bytes.
        actual: usize,
    },
    /// Hex string contained a non-lowercase-hex byte.
    InvalidHexDigit {
        /// Byte index within the input string.
        index: usize,
        /// Offending byte value.
        byte: u8,
    },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { axis } => {
                write!(f, "tensor dimension at axis {axis} must be >= 1")
            }
            Self::ShapeOverflow => write!(f, "shape element count overflows usize"),
            Self::ByteLengthOverflow => write!(f, "tensor byte length overflows usize"),
            Self::IncompatibleBroadcast {
                left,
                right,
                axis_from_right,
            } => write!(
                f,
                "incompatible broadcast dimensions {left} and {right} at axis_from_right {axis_from_right}"
            ),
            Self::UnknownDType => write!(f, "unknown MLIR dtype name"),
            Self::InvalidHexLength { expected, actual } => {
                write!(f, "invalid hex length: expected {expected}, got {actual}")
            }
            Self::InvalidHexDigit { index, byte } => {
                write!(f, "invalid lowercase hex byte 0x{byte:02x} at index {index}")
            }
        }
    }
}

impl core::error::Error for CoreError {}

#[cfg(test)]
mod tests {
    use alloc::format;
    use core::error::Error;

    use super::CoreError;

    #[test]
    fn error_implements_core_traits() {
        let err = CoreError::ShapeOverflow;
        let cloned = err.clone();
        assert_eq!(err, cloned);
        assert_eq!(format!("{err}"), "shape element count overflows usize");
        let dyn_err: &dyn Error = &err;
        assert!(dyn_err.source().is_none());
        assert!(!format!("{err:?}").is_empty());
    }

    #[test]
    fn error_display_variants_are_informative() {
        assert_eq!(
            format!("{}", CoreError::ZeroDimension { axis: 2 }),
            "tensor dimension at axis 2 must be >= 1"
        );
        assert_eq!(
            format!("{}", CoreError::ByteLengthOverflow),
            "tensor byte length overflows usize"
        );
        assert_eq!(
            format!(
                "{}",
                CoreError::IncompatibleBroadcast {
                    left: 3,
                    right: 5,
                    axis_from_right: 1,
                }
            ),
            "incompatible broadcast dimensions 3 and 5 at axis_from_right 1"
        );
        assert_eq!(
            format!("{}", CoreError::UnknownDType),
            "unknown MLIR dtype name"
        );
        assert_eq!(
            format!(
                "{}",
                CoreError::InvalidHexLength {
                    expected: 64,
                    actual: 10,
                }
            ),
            "invalid hex length: expected 64, got 10"
        );
        assert_eq!(
            format!(
                "{}",
                CoreError::InvalidHexDigit {
                    index: 4,
                    byte: b'A',
                }
            ),
            "invalid lowercase hex byte 0x41 at index 4"
        );
    }
}
