// SPDX-License-Identifier: Apache-2.0

//! Typed StableHLO + OpenXLA Shardy IR, IEEE-754 safe compiler passes, SPMD interpreter,
//! and differential fuzzer for XLAxiom.
//!
//! # Examples
//!
//! ```rust
//! use xlaxiom_core::{DType, Shape};
//! use xlaxiom_ir::{
//!     emit_mlir, estimate_module_cost, parse_mlir, ModuleBuilder, OpKind, TensorType,
//! };
//!
//! let mut b = ModuleBuilder::new("doc_example");
//! let ty = TensorType::new(Shape::new(vec![4]).expect("non-zero dim"), DType::F32);
//! let x = b.add_input(ty.clone(), None);
//! let sq = b.add_op(OpKind::Multiply { lhs: x, rhs: x }, ty, None);
//! let module = b.finish(vec![sq]);
//!
//! let mlir = emit_mlir(&module);
//! let roundtrip = parse_mlir(&mlir).expect("valid MLIR");
//! assert_eq!(emit_mlir(&roundtrip), mlir);
//! let cost = estimate_module_cost(&roundtrip).expect("cost report");
//! assert_eq!(cost.op_count, 1);
//! ```

#![forbid(unsafe_code)]

pub mod abstract_interp;
pub mod capability;
pub mod cost;
pub mod egraph;
pub mod error;
pub mod fuzzer;
pub mod interp;
pub mod ir;
pub mod mlir;
pub mod passes;
pub mod verify;

pub use abstract_interp::{
    analyze_module_precision, HazardKind, HazardSeverity, PrecisionAuditReport, PrecisionFormat,
    PrecisionHazard, ScalarInterval,
};
pub use capability::{
    compiler_capabilities, negotiate_stablehlo_text_version, negotiate_vhlo_bytecode_version,
    CompatibilityStatus, CompilerCapabilities, IrFormat, IrProfileCapability, SemVer,
    COMPILE_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION, STABLEHLO_TEXT_PROFILE_VERSION,
    VHLO_BACKWARD_COMPAT_YEARS, VHLO_FORWARD_COMPAT_YEARS,
};
pub use cost::{estimate_module_cost, ModuleCostReport};
pub use egraph::{EClassId, EGraph, EGraphCostConfig, EGraphOptimizerPass, EGraphStats, ENodeOp};
pub use error::IrError;
pub use fuzzer::{
    minimize_counterexample, run_differential_fuzz, run_mutation_sharpness_checks, FuzzConfig,
    FuzzReport, MutationSharpnessReport,
};
pub use interp::{
    compare_outputs, compare_outputs_with_tolerance, eval_reference, eval_spmd, SpmdResult,
    TensorValue,
};
pub use ir::{
    f16_bits_to_f32, f32_to_f16_bits_rne, DimSharding, LiteralData, MeshAxis, Module,
    ModuleBuilder, OpKind, Operation, ReduceKind, SdyMesh, TensorSharding, TensorType, ValueArg,
    ValueId,
};
pub use mlir::{emit_mlir, parse_mlir};
pub use passes::{
    run_passes, CommonSubexpressionEliminationPass, CompilerPass, DeadCodeEliminationPass,
    Ieee754SafeAlgebraicSimplifyPass, ShardyPropagationAndCollectivePass,
    UnsafeFastMathMutationPass,
};
pub use verify::{verify_module, verify_tensor_sharding};
