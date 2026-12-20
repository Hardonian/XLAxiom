// SPDX-License-Identifier: Apache-2.0

//! Structured error types for `xlaxiom-ir`.

use std::fmt;

use xlaxiom_core::{CoreError, DType};

use crate::ir::ValueId;

/// Errors returned by IR validation, MLIR parsing, compiler passes, interpretation, and fuzzing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrError {
    /// Error propagated from `xlaxiom-core` (shape overflow, unknown dtype, etc.).
    Core(CoreError),
    /// Invalid identifier syntax for module, mesh, or axis names.
    InvalidIdentifier {
        /// Identifier category (`"module"`, `"mesh"`, or `"axis"`).
        kind: &'static str,
        /// Offending name string.
        name: String,
    },
    /// Duplicate SSA `ValueId` definition.
    DuplicateValueId(ValueId),
    /// Reference to an undefined SSA `ValueId`.
    UndefinedValueId(ValueId),
    /// Operand used before its defining operation in program order (dominance violation).
    NonDominatedUse {
        /// Result `ValueId` of the operation containing the invalid use.
        op_result: ValueId,
        /// Referenced operand `ValueId` that was not defined earlier.
        operand: ValueId,
    },
    /// Duplicate Shardy mesh name in module.
    DuplicateMeshName(String),
    /// Reference to an undeclared Shardy mesh.
    UnknownMesh(String),
    /// Duplicate axis name inside a Shardy mesh.
    DuplicateMeshAxis {
        /// Mesh name.
        mesh: String,
        /// Duplicate axis name.
        axis: String,
    },
    /// Reference to an undeclared axis in a Shardy mesh.
    UnknownMeshAxis {
        /// Mesh name.
        mesh: String,
        /// Undeclared axis name.
        axis: String,
    },
    /// Shardy mesh axis size must be `>= 1`.
    InvalidMeshAxisSize {
        /// Mesh name.
        mesh: String,
        /// Axis name.
        axis: String,
        /// Invalid size (`0`).
        size: usize,
    },
    /// Total device count in a Shardy mesh overflows `usize`.
    MeshOverflow(String),
    /// A declared mesh must contain at least one axis.
    EmptyMesh(String),
    /// No propagation steps were allowed.
    ZeroShardingIterations,
    /// Lowering cannot allocate fresh SSA IDs for this input.
    ValueIdOverflow,
    /// Sharding propagation exhausted its bounded iteration budget.
    ShardingDidNotConverge(usize),
    /// The declared StableHLO text profile is unsupported.
    UnsupportedStablehloVersion(String),
    /// Module has no output values.
    EmptyOutputs,
    /// Mesh axis used more than once in the same `TensorSharding`.
    DuplicateAxisInSharding {
        /// Mesh name.
        mesh: String,
        /// Repeated axis name.
        axis: String,
    },
    /// Number of `dim_shardings` does not match tensor rank.
    ShardingRankMismatch {
        /// Tensor rank.
        expected: usize,
        /// `dim_shardings.len()`.
        actual: usize,
    },
    /// Tensor dimension size is not evenly divisible by its sharding factor.
    DimensionNotDivisible {
        /// Dimension index.
        dim: usize,
        /// Global dimension size.
        size: usize,
        /// Product of mesh axis sizes sharding this dimension.
        factor: usize,
    },
    /// Shape or element type mismatch against inferred operation signature.
    TypeMismatch {
        /// Context string describing where the mismatch occurred.
        context: &'static str,
        /// Expected type description.
        expected: String,
        /// Observed type description.
        actual: String,
    },
    /// Operation does not support the given element dtype.
    UnsupportedDType {
        /// Operation mnemonic.
        op: &'static str,
        /// Rejected dtype.
        dtype: DType,
    },
    /// Transpose permutation is not a valid bijection on `0..rank`.
    InvalidTranspose {
        /// Input tensor rank.
        rank: usize,
        /// Supplied permutation vector.
        permutation: Vec<usize>,
    },
    /// Invalid `stablehlo.dot_general` configuration or dimension mismatch.
    InvalidDotGeneral {
        /// Detailed failure reason.
        reason: String,
    },
    /// Reshape failed to preserve total element count.
    InvalidReshape {
        /// Input element count.
        input_elements: usize,
        /// Output element count.
        output_elements: usize,
    },
    /// Invalid `stablehlo.broadcast_in_dim` specification.
    InvalidBroadcast {
        /// Detailed failure reason.
        reason: String,
    },
    /// Invalid `stablehlo.reduce` specification.
    InvalidReduction {
        /// Detailed failure reason.
        reason: String,
    },
    /// Invalid Shardy op or sharding constraint invariant.
    InvalidShardyOp {
        /// Detailed failure reason.
        reason: String,
    },
    /// Constant literal element count does not match tensor shape.
    LiteralCountMismatch {
        /// Expected element count from tensor shape.
        expected: usize,
        /// Observed literal element count.
        actual: usize,
    },
    /// Constant literal element dtype does not match declared tensor dtype.
    LiteralDTypeMismatch {
        /// Declared tensor dtype.
        expected: DType,
        /// Literal storage dtype.
        actual: DType,
    },
    /// Boolean literal contained a byte value other than `0` or `1`.
    InvalidBoolLiteral(u8),
    /// Strict MLIR parser failure.
    MlirParseError {
        /// 1-based source line number.
        line: usize,
        /// Parse error message.
        message: String,
    },
    /// Compiler pass execution error.
    PassError {
        /// Pass name.
        pass: &'static str,
        /// Failure reason.
        message: String,
    },
    /// Runtime interpreter error (shape/sharding mismatch or invalid runtime input).
    InterpError(String),
    /// Integer division by zero during interpretation.
    DivisionByZero,
    /// Differential fuzzing or mutation-sharpness check detected a violation.
    FuzzFailure(String),
}

impl From<CoreError> for IrError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(err) => write!(f, "{err}"),
            Self::InvalidIdentifier { kind, name } => {
                write!(f, "invalid {kind} identifier: {name:?}")
            }
            Self::DuplicateValueId(id) => write!(f, "duplicate SSA value {id}"),
            Self::UndefinedValueId(id) => write!(f, "undefined SSA value {id}"),
            Self::NonDominatedUse { op_result, operand } => {
                write!(
                    f,
                    "SSA dominance violation: {op_result} references {operand} before definition"
                )
            }
            Self::DuplicateMeshName(name) => write!(f, "duplicate Shardy mesh @{name}"),
            Self::UnknownMesh(name) => write!(f, "unknown Shardy mesh @{name}"),
            Self::DuplicateMeshAxis { mesh, axis } => {
                write!(f, "duplicate axis {axis:?} in Shardy mesh @{mesh}")
            }
            Self::UnknownMeshAxis { mesh, axis } => {
                write!(f, "unknown axis {axis:?} in Shardy mesh @{mesh}")
            }
            Self::InvalidMeshAxisSize { mesh, axis, size } => {
                write!(
                    f,
                    "invalid size {size} for axis {axis:?} in Shardy mesh @{mesh}"
                )
            }
            Self::ZeroShardingIterations => write!(f, "sharding needs at least one iteration"),
            Self::ValueIdOverflow => write!(f, "no room for new SSA values; renumber input values"),
            Self::EmptyMesh(name) => write!(f, "mesh @{name} needs at least one axis"),
            Self::ShardingDidNotConverge(n) => write!(f, "sharding did not stabilize in {n} iterations"),
            Self::UnsupportedStablehloVersion(v) => write!(f, "unsupported StableHLO text version {v:?}, expected {}", crate::mlir::STABLEHLO_VERSION),
            Self::MeshOverflow(name) => write!(f, "device count overflows usize in mesh @{name}"),
            Self::EmptyOutputs => write!(f, "module must return at least one output value"),
            Self::DuplicateAxisInSharding { mesh, axis } => {
                write!(
                    f,
                    "axis {axis:?} violates exclusivity in sharding on mesh @{mesh}"
                )
            }
            Self::ShardingRankMismatch { expected, actual } => {
                write!(
                    f,
                    "sharding rank mismatch: expected {expected} dims, got {actual}"
                )
            }
            Self::DimensionNotDivisible { dim, size, factor } => {
                write!(
                    f,
                    "dimension {dim} of size {size} is not divisible by sharding factor {factor}"
                )
            }
            Self::TypeMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "type mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::UnsupportedDType { op, dtype } => {
                write!(f, "operation {op} does not support dtype {dtype}")
            }
            Self::InvalidTranspose { rank, permutation } => {
                write!(
                    f,
                    "invalid transpose permutation {permutation:?} for rank {rank}"
                )
            }
            Self::InvalidDotGeneral { reason } => write!(f, "invalid dot_general: {reason}"),
            Self::InvalidReshape {
                input_elements,
                output_elements,
            } => write!(
                f,
                "reshape element count mismatch: input has {input_elements}, output has {output_elements}"
            ),
            Self::InvalidBroadcast { reason } => write!(f, "invalid broadcast_in_dim: {reason}"),
            Self::InvalidReduction { reason } => write!(f, "invalid reduce: {reason}"),
            Self::InvalidShardyOp { reason } => write!(f, "invalid Shardy op: {reason}"),
            Self::LiteralCountMismatch { expected, actual } => {
                write!(
                    f,
                    "constant literal element count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::LiteralDTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "constant literal dtype mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidBoolLiteral(byte) => {
                write!(f, "invalid boolean literal byte {byte} (expected 0 or 1)")
            }
            Self::MlirParseError { line, message } => {
                write!(f, "MLIR parse error at line {line}: {message}")
            }
            Self::PassError { pass, message } => write!(f, "pass {pass} failed: {message}"),
            Self::InterpError(msg) => write!(f, "interpreter error: {msg}"),
            Self::DivisionByZero => write!(f, "integer division by zero"),
            Self::FuzzFailure(msg) => write!(f, "differential fuzzing failure: {msg}"),
        }
    }
}

impl std::error::Error for IrError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(err) => Some(err),
            _ => None,
        }
    }
}
