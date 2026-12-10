// SPDX-License-Identifier: Apache-2.0

//! Tensor scalar data types and MLIR dialect mapping.

use core::fmt;

use crate::error::CoreError;

/// Supported scalar element types across XLAxiom IR and runtime verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    /// IEEE-754 binary16 floating-point (`f16`).
    F16,
    /// Google Brain 16-bit floating-point (`bf16`).
    BF16,
    /// IEEE-754 binary32 floating-point (`f32`).
    F32,
    /// IEEE-754 binary64 floating-point (`f64`).
    F64,
    /// Signed 32-bit integer (`i32`).
    I32,
    /// Signed 64-bit integer (`i64`).
    I64,
    /// Boolean predicate (`i1`, stored as 1 byte per element).
    Bool,
}

impl DType {
    /// Storage width in bytes per element.
    #[must_use]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Bool => 1,
        }
    }

    /// Returns `true` if `self` is a floating-point representation.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    /// Canonical StableHLO/MLIR element type name.
    #[must_use]
    pub const fn mlir_name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::Bool => "i1",
        }
    }

    /// Parses a canonical StableHLO/MLIR element type name.
    pub fn from_mlir_name(name: &str) -> Result<Self, CoreError> {
        match name {
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "i32" => Ok(Self::I32),
            "i64" => Ok(Self::I64),
            "i1" => Ok(Self::Bool),
            _ => Err(CoreError::UnknownDType),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mlir_name())
    }
}

#[cfg(test)]
mod tests {
    use super::DType;
    use crate::error::CoreError;

    #[test]
    fn dtype_properties_and_mlir_roundtrip() {
        let all = [
            (DType::F16, 2, true, "f16"),
            (DType::BF16, 2, true, "bf16"),
            (DType::F32, 4, true, "f32"),
            (DType::F64, 8, true, "f64"),
            (DType::I32, 4, false, "i32"),
            (DType::I64, 8, false, "i64"),
            (DType::Bool, 1, false, "i1"),
        ];
        for (dt, width, is_fp, mlir) in all {
            assert_eq!(dt.byte_width(), width);
            assert_eq!(dt.is_float(), is_fp);
            assert_eq!(dt.mlir_name(), mlir);
            assert_eq!(DType::from_mlir_name(mlir), Ok(dt));
        }
    }

    #[test]
    fn dtype_rejects_invalid_mlir_names() {
        for bad in ["", "f8", "float32", "F32", "bool", "i8", "ui32", " f32"] {
            assert_eq!(DType::from_mlir_name(bad), Err(CoreError::UnknownDType));
        }
    }
}
