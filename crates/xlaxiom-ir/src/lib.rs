// SPDX-License-Identifier: Apache-2.0

//! Typed StableHLO + OpenXLA Shardy IR, IEEE-754 safe compiler passes, SPMD interpreter,
//! and differential fuzzer for XLAxiom.

#![forbid(unsafe_code)]

pub mod cost;
pub mod error;
pub mod fuzzer;
pub mod interp;
pub mod ir;
pub mod mlir;
pub mod passes;
pub mod verify;

pub use cost::{estimate_module_cost, ModuleCostReport};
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
