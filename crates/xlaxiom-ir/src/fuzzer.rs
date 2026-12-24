// SPDX-License-Identifier: Apache-2.0

//! Deterministic differential fuzzer, node/shape delta-minimizer, and mutation-sharpness suite.

use std::collections::{BTreeMap, BTreeSet};

use xlaxiom_core::{DType, Shape, SplitMix64};

use crate::egraph::EGraphOptimizerPass;
use crate::error::IrError;
use crate::interp::{
    compare_outputs, compare_outputs_with_tolerance, eval_reference, eval_spmd, TensorValue,
};
use crate::ir::{
    f32_to_f16_bits_rne, DimSharding, LiteralData, MeshAxis, Module, ModuleBuilder, OpKind,
    ReduceKind, SdyMesh, TensorSharding, TensorType, ValueId,
};
use crate::mlir::{emit_mlir, parse_mlir};
use crate::passes::{
    run_passes, CommonSubexpressionEliminationPass, CompilerPass, DeadCodeEliminationPass,
    Ieee754SafeAlgebraicSimplifyPass, ShardyPropagationAndCollectivePass,
    UnsafeFastMathMutationPass,
};
use crate::verify::verify_module;

/// Configuration for [`run_differential_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzConfig {
    /// Number of randomized valid IR programs to generate and cross-check.
    pub iterations: usize,
    /// Deterministic SplitMix64 root seed.
    pub seed: u64,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            iterations: 2500,
            seed: 0x584c_4178_696f_6d33,
        }
    }
}

/// Summary report emitted by [`run_differential_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzReport {
    /// Number of randomized differential fuzz iterations completed.
    pub iterations_completed: usize,
    /// Number of MLIR print/parse roundtrip checks verified.
    pub mlir_roundtrips_verified: usize,
    /// Number of 4-pass compiler pipeline executions verified.
    pub passes_verified: usize,
    /// Number of multi-device SPMD simulations verified against global reference.
    pub spmd_executions_verified: usize,
    /// Mutation-sharpness verification results for unsound fast-math and omitted `SdyAllReduce`.
    pub mutation_sharpness: MutationSharpnessReport,
}

/// Results of the built-in negative checks proving the fuzzer and minimizer catch injected bugs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutationSharpnessReport {
    /// Whether the `-0.0 + +0.0 -> -0.0` fast-math mutation was caught and minimized.
    pub fast_math_caught: bool,
    /// Operation count before minimization for the fast-math counterexample.
    pub fast_math_orig_ops: usize,
    /// Operation count after minimization for the fast-math counterexample.
    pub fast_math_min_ops: usize,
    /// Total input element count before minimization for the fast-math counterexample.
    pub fast_math_orig_elems: usize,
    /// Total input element count after minimization for the fast-math counterexample.
    pub fast_math_min_elems: usize,
    /// Whether the omitted `SdyAllReduce` mutation was caught and minimized.
    pub omitted_all_reduce_caught: bool,
    /// Operation count before minimization for the omitted-`AllReduce` counterexample.
    pub omitted_all_reduce_orig_ops: usize,
    /// Operation count after minimization for the omitted-`AllReduce` counterexample.
    pub omitted_all_reduce_min_ops: usize,
    /// Total input element count before minimization for the omitted-`AllReduce` counterexample.
    pub omitted_all_reduce_orig_elems: usize,
    /// Total input element count after minimization for the omitted-`AllReduce` counterexample.
    pub omitted_all_reduce_min_elems: usize,
}

/// Runs the bounded deterministic differential fuzzer plus built-in mutation-sharpness checks.
pub fn run_differential_fuzz(config: &FuzzConfig) -> Result<FuzzReport, IrError> {
    if config.iterations == 0 {
        return Err(IrError::FuzzFailure("iterations must be >= 1".into()));
    }
    let mut rng = SplitMix64::new(config.seed);
    let mut mlir_roundtrips_verified = 0usize;
    let mut passes_verified = 0usize;
    let mut spmd_executions_verified = 0usize;

    let shardy_pass = ShardyPropagationAndCollectivePass::new();
    let alg_pass = Ieee754SafeAlgebraicSimplifyPass::new();
    let egraph_pass = EGraphOptimizerPass::new();
    let cse_pass = CommonSubexpressionEliminationPass::new();
    let dce_pass = DeadCodeEliminationPass::new();
    let pipeline: [&dyn CompilerPass; 5] =
        [&shardy_pass, &alg_pass, &egraph_pass, &cse_pass, &dce_pass];

    for iter in 0..config.iterations {
        let iter_seed = rng.next_u64();
        let mut iter_rng = SplitMix64::new(iter_seed);
        let (module, inputs, has_sharded_float_reduce) =
            generate_random_module(&mut iter_rng, iter);

        // 1. Static verifier check.
        verify_module(&module)?;

        // 2. MLIR canonical roundtrip on source IR.
        let mlir_src_1 = emit_mlir(&module);
        let parsed_src = parse_mlir(&mlir_src_1)?;
        let mlir_src_2 = emit_mlir(&parsed_src);
        if mlir_src_1 != mlir_src_2 {
            return Err(IrError::FuzzFailure(format!(
                "iter {iter}: source MLIR roundtrip mismatch"
            )));
        }
        mlir_roundtrips_verified += 1;

        // 3. Run full 4-pass compiler pipeline.
        let compiled = run_passes(&module, &pipeline)?;
        passes_verified += 1;

        // 4. MLIR canonical roundtrip on compiled IR.
        let mlir_opt_1 = emit_mlir(&compiled);
        let parsed_opt = parse_mlir(&mlir_opt_1)?;
        let mlir_opt_2 = emit_mlir(&parsed_opt);
        if mlir_opt_1 != mlir_opt_2 {
            return Err(IrError::FuzzFailure(format!(
                "iter {iter}: compiled MLIR roundtrip mismatch"
            )));
        }
        mlir_roundtrips_verified += 1;

        // 5. Differential execution: global reference(orig) == global reference(compiled) bit-exact.
        let ref_orig = eval_reference(&module, &inputs)?;
        let ref_opt = eval_reference(&compiled, &inputs)?;
        if let Err(reason) = compare_outputs(&ref_orig, &ref_opt, 0, true) {
            let (min_mod, min_in) = minimize_counterexample(&module, &inputs, |m, ins| {
                let Ok(c) = run_passes(m, &pipeline) else {
                    return false;
                };
                let (Ok(ro), Ok(rc)) = (eval_reference(m, ins), eval_reference(&c, ins)) else {
                    return false;
                };
                compare_outputs(&ro, &rc, 0, true).is_err()
            });
            return Err(IrError::FuzzFailure(format!(
                "iter {iter} (seed=0x{iter_seed:016x}): reference pass divergence: {reason}; minimized ops={} inputs={}",
                min_mod.ops.len(),
                min_in.len()
            )));
        }

        // 6. Differential execution: global reference(compiled) == SPMD(compiled).
        let spmd = eval_spmd(&compiled, &inputs)?;
        let (max_ulp, rtol, atol, exact_signed_zero) = if has_sharded_float_reduce {
            let dt = module.type_of(module.outputs[0]).map(|t| t.dtype);
            match dt {
                Some(DType::F64) => (64, 1e-8, 1e-10, false),
                Some(DType::F16 | DType::BF16) => (64, 2e-2, 1e-2, false),
                _ => (64, 1e-3, 1e-4, false),
            }
        } else {
            (0, 0.0, 0.0, true)
        };
        let spmd_cmp = compare_outputs_with_tolerance(
            &ref_opt,
            &spmd.global_outputs,
            max_ulp,
            rtol,
            atol,
            exact_signed_zero,
        );
        let spmd_mismatch =
            spmd.has_unreduced_output || spmd.has_replica_divergence || spmd_cmp.is_err();
        if spmd_mismatch {
            let detail = if spmd.has_unreduced_output {
                "unreduced output".to_string()
            } else if spmd.has_replica_divergence {
                "replica divergence".to_string()
            } else {
                spmd_cmp.err().unwrap_or_default()
            };
            let (min_mod, min_in) = minimize_counterexample(&module, &inputs, |m, ins| {
                let Ok(c) = run_passes(m, &pipeline) else {
                    return false;
                };
                let (Ok(ro), Ok(sp)) = (eval_reference(&c, ins), eval_spmd(&c, ins)) else {
                    return false;
                };
                sp.has_unreduced_output
                    || sp.has_replica_divergence
                    || compare_outputs_with_tolerance(
                        &ro,
                        &sp.global_outputs,
                        max_ulp,
                        rtol,
                        atol,
                        exact_signed_zero,
                    )
                    .is_err()
            });
            return Err(IrError::FuzzFailure(format!(
                "iter {iter} (seed=0x{iter_seed:016x}): SPMD divergence ({detail}); minimized ops={} inputs={}",
                min_mod.ops.len(),
                min_in.len()
            )));
        }
        spmd_executions_verified += 1;
    }

    let mutation_sharpness = run_mutation_sharpness_checks()?;

    Ok(FuzzReport {
        iterations_completed: config.iterations,
        mlir_roundtrips_verified,
        passes_verified,
        spmd_executions_verified,
        mutation_sharpness,
    })
}

/// Verifies that injected compiler bugs (unsound fast-math `-0.0 + +0.0` AND omitted `SdyAllReduce`)
/// are detected by the differential oracle and delta-minimized down to minimal counterexamples.
pub fn run_mutation_sharpness_checks() -> Result<MutationSharpnessReport, IrError> {
    // Negative Check 1: Unsound fast-math (`x + +0.0 -> x` breaking `-0.0 + +0.0 == +0.0`).
    let mut b1 = ModuleBuilder::new("fast_math_mutant_seed");
    let ty1 = TensorType::from_dims(vec![4, 4], DType::F32)?;
    let x = b1.add_input(ty1.clone(), None);
    let unused = b1.add_input(ty1.clone(), None);
    let neg_unused = b1.add_op(OpKind::Negate { input: unused }, ty1.clone(), None);
    let pos_zero = b1.add_op(
        OpKind::Constant {
            value: LiteralData::from_f32_slice(&[0.0_f32; 16]),
        },
        ty1.clone(),
        None,
    );
    let one = b1.add_op(
        OpKind::Constant {
            value: LiteralData::from_f32_slice(&[1.0_f32; 16]),
        },
        ty1.clone(),
        None,
    );
    let scaled = b1.add_op(OpKind::Multiply { lhs: x, rhs: one }, ty1.clone(), None);
    let added_zero = b1.add_op(
        OpKind::Add {
            lhs: scaled,
            rhs: pos_zero,
        },
        ty1.clone(),
        None,
    );
    let negated_twice = b1.add_op(OpKind::Negate { input: added_zero }, ty1.clone(), None);
    let _dead = b1.add_op(
        OpKind::Add {
            lhs: neg_unused,
            rhs: one,
        },
        ty1,
        None,
    );
    let mod1 = b1.finish(vec![negated_twice]);

    let mut x_vals = vec![1.0_f32; 16];
    x_vals[7] = -0.0_f32;
    let in1 = vec![
        TensorValue::from_f32(vec![4, 4], x_vals)?,
        TensorValue::from_f32(vec![4, 4], vec![2.0_f32; 16])?,
    ];

    let unsafe_pass = UnsafeFastMathMutationPass::new();
    let dce = DeadCodeEliminationPass::new();
    let unsafe_pipeline: [&dyn CompilerPass; 2] = [&unsafe_pass, &dce];

    let fast_math_fails = |m: &Module, ins: &[TensorValue]| -> bool {
        let Ok(c) = run_passes(m, &unsafe_pipeline) else {
            return false;
        };
        let (Ok(r0), Ok(r1)) = (eval_reference(m, ins), eval_reference(&c, ins)) else {
            return false;
        };
        compare_outputs(&r0, &r1, 0, true).is_err()
    };

    if !fast_math_fails(&mod1, &in1) {
        return Err(IrError::FuzzFailure(
            "mutation-sharpness failure: unsound fast-math mutation was not caught".to_string(),
        ));
    }

    // Confirm sound pass does NOT fail on the same seed.
    let safe_pass = Ieee754SafeAlgebraicSimplifyPass::new();
    let safe_compiled = run_passes(&mod1, &[&safe_pass, &dce])?;
    let ref_orig = eval_reference(&mod1, &in1)?;
    let ref_safe = eval_reference(&safe_compiled, &in1)?;
    compare_outputs(&ref_orig, &ref_safe, 0, true).map_err(|e| {
        IrError::FuzzFailure(format!(
            "sound algebraic simplify unexpectedly diverged on fast-math seed: {e}"
        ))
    })?;

    let fast_math_orig_ops = mod1.ops.len();
    let fast_math_orig_elems: usize = in1.iter().map(|v| v.data.len()).sum();
    let (min_mod1, min_in1) = minimize_counterexample(&mod1, &in1, fast_math_fails);
    let fast_math_min_ops = min_mod1.ops.len();
    let fast_math_min_elems: usize = min_in1.iter().map(|v| v.data.len()).sum();

    if fast_math_min_ops >= fast_math_orig_ops || fast_math_min_elems >= fast_math_orig_elems {
        return Err(IrError::FuzzFailure(format!(
            "fast-math delta-minimizer failed to shrink counterexample: ops {fast_math_orig_ops}->{fast_math_min_ops}, elems {fast_math_orig_elems}->{fast_math_min_elems}"
        )));
    }
    if fast_math_min_ops > 2 || fast_math_min_elems > 1 {
        return Err(IrError::FuzzFailure(format!(
            "fast-math delta-minimizer did not reach minimal counterexample: ops={fast_math_min_ops}, elems={fast_math_min_elems}"
        )));
    }

    // Negative Check 2: Omitted `SdyAllReduce` on 2x2 Shardy `DotGeneral`.
    let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)]);
    let mut b2 = ModuleBuilder::new("omitted_all_reduce_seed");
    b2.add_mesh(mesh);
    let ty2 = TensorType::from_dims(vec![4, 4], DType::F32)?;
    let s_a = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["x".to_string()]),
            DimSharding::closed(vec!["y".to_string()]),
        ],
    );
    let s_b = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["y".to_string()]),
            DimSharding::replicated(),
        ],
    );
    let a = b2.add_input(ty2.clone(), Some(s_a));
    let b = b2.add_input(ty2.clone(), Some(s_b));
    let a_neg = b2.add_op(OpKind::Negate { input: a }, ty2.clone(), None);
    let a_restored = b2.add_op(OpKind::Negate { input: a_neg }, ty2.clone(), None);
    let dot = b2.add_op(
        OpKind::DotGeneral {
            lhs: a_restored,
            rhs: b,
            lhs_batching_dims: vec![],
            rhs_batching_dims: vec![],
            lhs_contracting_dims: vec![1],
            rhs_contracting_dims: vec![0],
        },
        ty2.clone(),
        None,
    );
    let out = b2.add_op(OpKind::Negate { input: dot }, ty2.clone(), None);
    let _dead2 = b2.add_op(OpKind::Abs { input: b }, ty2, None);
    let mod2 = b2.finish(vec![out]);

    let a_vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    let b_vals: Vec<f32> = (1..=16).map(|v| (v * 2) as f32).collect();
    let in2 = vec![
        TensorValue::from_f32(vec![4, 4], a_vals)?,
        TensorValue::from_f32(vec![4, 4], b_vals)?,
    ];

    let mutant_shardy = ShardyPropagationAndCollectivePass::with_omitted_all_reduce_mutation();
    let omitted_ar_fails = |m: &Module, ins: &[TensorValue]| -> bool {
        let Ok(c) = run_passes(m, &[&mutant_shardy, &dce]) else {
            return false;
        };
        let (Ok(ro), Ok(sp)) = (eval_reference(m, ins), eval_spmd(&c, ins)) else {
            return false;
        };
        sp.has_unreduced_output
            || sp.has_replica_divergence
            || compare_outputs(&ro, &sp.global_outputs, 64, false).is_err()
    };

    if !omitted_ar_fails(&mod2, &in2) {
        return Err(IrError::FuzzFailure(
            "mutation-sharpness failure: omitted SdyAllReduce mutation was not caught".to_string(),
        ));
    }

    // Confirm sound Shardy pass passes cleanly on the same seed.
    let sound_shardy = ShardyPropagationAndCollectivePass::new();
    let sound_compiled = run_passes(&mod2, &[&sound_shardy, &dce])?;
    let sound_ref = eval_reference(&mod2, &in2)?;
    let sound_spmd = eval_spmd(&sound_compiled, &in2)?;
    if sound_spmd.has_unreduced_output || sound_spmd.has_replica_divergence {
        return Err(IrError::FuzzFailure(
            "sound Shardy pass left unreduced/divergent output on DotGeneral seed".to_string(),
        ));
    }
    compare_outputs(&sound_ref, &sound_spmd.global_outputs, 0, true).map_err(|e| {
        IrError::FuzzFailure(format!(
            "sound Shardy pass diverged on DotGeneral seed: {e}"
        ))
    })?;

    let omitted_all_reduce_orig_ops = mod2.ops.len();
    let omitted_all_reduce_orig_elems: usize = in2.iter().map(|v| v.data.len()).sum();
    let (min_mod2, min_in2) = minimize_counterexample(&mod2, &in2, omitted_ar_fails);
    let omitted_all_reduce_min_ops = min_mod2.ops.len();
    let omitted_all_reduce_min_elems: usize = min_in2.iter().map(|v| v.data.len()).sum();

    if omitted_all_reduce_min_ops >= omitted_all_reduce_orig_ops
        || omitted_all_reduce_min_elems >= omitted_all_reduce_orig_elems
    {
        return Err(IrError::FuzzFailure(format!(
            "omitted SdyAllReduce delta-minimizer failed to shrink counterexample: ops {omitted_all_reduce_orig_ops}->{omitted_all_reduce_min_ops}, elems {omitted_all_reduce_orig_elems}->{omitted_all_reduce_min_elems}"
        )));
    }
    if omitted_all_reduce_min_ops > 1 || omitted_all_reduce_min_elems > 8 {
        return Err(IrError::FuzzFailure(format!(
            "omitted SdyAllReduce delta-minimizer did not reach minimal 2x2 DotGeneral: ops={omitted_all_reduce_min_ops}, elems={omitted_all_reduce_min_elems}"
        )));
    }

    Ok(MutationSharpnessReport {
        fast_math_caught: true,
        fast_math_orig_ops,
        fast_math_min_ops,
        fast_math_orig_elems,
        fast_math_min_elems,
        omitted_all_reduce_caught: true,
        omitted_all_reduce_orig_ops,
        omitted_all_reduce_min_ops,
        omitted_all_reduce_orig_elems,
        omitted_all_reduce_min_elems,
    })
}

/// Node and shape delta-minimizer preserving a caller-supplied failure predicate.
///
/// Shrinks:
/// 1. Output list down to the smallest failing subset.
/// 2. Operation sequence via DCE, operand bypassing, and ddmin chunk removal.
/// 3. Unused module inputs.
/// 4. Input/op tensor dimensions down toward minimal mesh-divisible sizes (and 0-D scalars when valid).
pub fn minimize_counterexample<F>(
    module: &Module,
    inputs: &[TensorValue],
    mut fails: F,
) -> (Module, Vec<TensorValue>)
where
    F: FnMut(&Module, &[TensorValue]) -> bool,
{
    let mut cur_mod = module.clone();
    let mut cur_in = inputs.to_vec();
    if !fails(&cur_mod, &cur_in) {
        return (cur_mod, cur_in);
    }

    // 1. Minimize outputs.
    if cur_mod.outputs.len() > 1 {
        let mut shrunk = false;
        for &out in &cur_mod.outputs {
            let mut cand = cur_mod.clone();
            cand.outputs = vec![out];
            if verify_module(&cand).is_ok() && fails(&cand, &cur_in) {
                cur_mod = cand;
                shrunk = true;
                break;
            }
        }
        if !shrunk {
            let mut idx = 0;
            while idx < cur_mod.outputs.len() && cur_mod.outputs.len() > 1 {
                let mut cand = cur_mod.clone();
                cand.outputs.remove(idx);
                if verify_module(&cand).is_ok() && fails(&cand, &cur_in) {
                    cur_mod = cand;
                } else {
                    idx += 1;
                }
            }
        }
    }

    // 2. Minimize operations (DCE + operand bypass + chunk ddmin).
    let dce = DeadCodeEliminationPass::new();
    loop {
        let mut changed = false;
        if let Ok(dce_mod) = dce.run(&cur_mod) {
            if dce_mod.ops.len() < cur_mod.ops.len() && fails(&dce_mod, &cur_in) {
                cur_mod = dce_mod;
                changed = true;
            }
        }

        // Try ddmin chunk deletion when ops.len() > 4.
        if cur_mod.ops.len() > 4 {
            let half = cur_mod.ops.len() / 2;
            for (start, end) in [(0, half), (half, cur_mod.ops.len())] {
                let mut cand = cur_mod.clone();
                cand.ops.drain(start..end);
                if verify_module(&cand).is_ok() && fails(&cand, &cur_in) {
                    cur_mod = cand;
                    changed = true;
                    break;
                }
            }
            if changed {
                continue;
            }
        }

        // Try bypassing each op with one of its type-compatible operands.
        let mut i = 0;
        while i < cur_mod.ops.len() {
            let target_id = cur_mod.ops[i].result;
            let target_ty = cur_mod.ops[i].ty.clone();
            let operands = cur_mod.ops[i].op.operands();
            let mut bypassed = false;
            for op_in in operands {
                if cur_mod.type_of(op_in) == Some(&target_ty) {
                    let mut cand = cur_mod.clone();
                    cand.ops.remove(i);
                    for later in &mut cand.ops[i..] {
                        later.op =
                            later
                                .op
                                .remap_operands(|id| if id == target_id { op_in } else { id });
                    }
                    for out in &mut cand.outputs {
                        if *out == target_id {
                            *out = op_in;
                        }
                    }
                    let cand_dce = dce.run(&cand).unwrap_or(cand);
                    if verify_module(&cand_dce).is_ok() && fails(&cand_dce, &cur_in) {
                        cur_mod = cand_dce;
                        changed = true;
                        bypassed = true;
                        break;
                    }
                }
            }
            if !bypassed {
                i += 1;
            }
        }

        if !changed {
            break;
        }
    }

    // 3. Prune unused inputs.
    let mut used_ids: BTreeSet<ValueId> = cur_mod.outputs.iter().copied().collect();
    for op in &cur_mod.ops {
        used_ids.extend(op.op.operands());
    }
    if cur_mod.inputs.iter().any(|a| !used_ids.contains(&a.id)) {
        let mut kept_args = Vec::new();
        let mut kept_vals = Vec::new();
        for (arg, val) in cur_mod.inputs.iter().zip(&cur_in) {
            if used_ids.contains(&arg.id) {
                kept_args.push(arg.clone());
                kept_vals.push(val.clone());
            }
        }
        let mut cand = cur_mod.clone();
        cand.inputs = kept_args;
        if verify_module(&cand).is_ok() && fails(&cand, &kept_vals) {
            cur_mod = cand;
            cur_in = kept_vals;
        }
    }

    // 4. Shrink tensor shapes while preserving mesh divisibility and edge values.
    // First try collapsing to 0-D scalars if valid (captures elementwise/constant failures).
    if let Some((scalar_mod, scalar_ins_list)) = try_scalar_candidates(&cur_mod, &cur_in) {
        for cand_in in scalar_ins_list {
            if verify_module(&scalar_mod).is_ok() && fails(&scalar_mod, &cand_in) {
                cur_mod = scalar_mod;
                cur_in = cand_in;
                return (cur_mod, cur_in);
            }
        }
    }

    // Otherwise shrink individual dimensions across inputs & dependent ops down to minimal divisible sizes.
    loop {
        let mut shrunk_any = false;
        for in_idx in 0..cur_mod.inputs.len() {
            let rank = cur_mod.inputs[in_idx].ty.rank();
            for dim in 0..rank {
                let cur_dim = cur_mod.inputs[in_idx].ty.dims()[dim];
                let factor = dim_sharding_factor(&cur_mod, in_idx, dim);
                let mut candidates = Vec::new();
                if factor < cur_dim {
                    candidates.push(factor);
                }
                if cur_dim / 2 > factor && (cur_dim / 2) % factor == 0 {
                    candidates.push(cur_dim / 2);
                }
                for new_dim in candidates {
                    if let Some((cand_mod, cand_ins_list)) =
                        try_shrink_dimension(&cur_mod, &cur_in, in_idx, dim, new_dim)
                    {
                        for cand_in in cand_ins_list {
                            if verify_module(&cand_mod).is_ok() && fails(&cand_mod, &cand_in) {
                                cur_mod = cand_mod;
                                cur_in = cand_in;
                                shrunk_any = true;
                                break;
                            }
                        }
                    }
                    if shrunk_any {
                        break;
                    }
                }
                if shrunk_any {
                    break;
                }
            }
            if shrunk_any {
                break;
            }
        }
        if !shrunk_any {
            break;
        }
    }

    (cur_mod, cur_in)
}

fn dim_sharding_factor(module: &Module, input_idx: usize, dim: usize) -> usize {
    let Some(sharding) = &module.inputs[input_idx].sharding else {
        return 1;
    };
    let Some(mesh) = module.meshes.iter().find(|m| m.name == sharding.mesh_name) else {
        return 1;
    };
    sharding.dim_shardings[dim].factor(mesh).unwrap_or(1).max(1)
}

fn try_scalar_candidates(
    module: &Module,
    inputs: &[TensorValue],
) -> Option<(Module, Vec<Vec<TensorValue>>)> {
    if inputs.is_empty() || inputs.iter().all(|v| v.ty.rank() == 0) {
        return None;
    }
    let mut cand = module.clone();
    for arg in &mut cand.inputs {
        arg.ty = TensorType::scalar(arg.ty.dtype);
        arg.sharding = arg
            .sharding
            .as_ref()
            .map(|s| TensorSharding::replicated(&s.mesh_name, 0));
    }
    for op in &mut cand.ops {
        op.ty = TensorType::scalar(op.ty.dtype);
        op.sharding = op
            .sharding
            .as_ref()
            .map(|s| TensorSharding::replicated(&s.mesh_name, 0));
        match &mut op.op {
            OpKind::Constant { value } => {
                *value = slice_literal_single(value, 0);
            }
            OpKind::SdyShardingConstraint { sharding, .. }
            | OpKind::SdyReshard { sharding, .. } => {
                *sharding = TensorSharding::replicated(&sharding.mesh_name, 0);
            }
            OpKind::Abs { .. }
            | OpKind::Negate { .. }
            | OpKind::Sqrt { .. }
            | OpKind::Exponential { .. }
            | OpKind::Log { .. }
            | OpKind::Sine { .. }
            | OpKind::Cosine { .. }
            | OpKind::Tanh { .. }
            | OpKind::Convert { .. }
            | OpKind::Add { .. }
            | OpKind::Subtract { .. }
            | OpKind::Multiply { .. }
            | OpKind::Divide { .. }
            | OpKind::Maximum { .. }
            | OpKind::Minimum { .. }
            | OpKind::SdyAllReduce { .. } => {}
            _ => return None,
        }
    }
    verify_module(&cand).ok()?;

    // Build candidate scalar input vectors picking edge indices (e.g. -0.0, NaN, subnormal) and 0.
    let mut interesting_indices = vec![0usize];
    for val in inputs {
        if let Some(idx) = find_first_edge_index(&val.data) {
            if !interesting_indices.contains(&idx) {
                interesting_indices.push(idx);
            }
        }
    }
    let mut out_variants = Vec::new();
    for idx in interesting_indices {
        let one_in: Vec<TensorValue> = inputs
            .iter()
            .map(|v| {
                let pick = idx.min(v.data.len().saturating_sub(1));
                TensorValue::new(
                    TensorType::scalar(v.ty.dtype),
                    slice_literal_single(&v.data, pick),
                )
                .expect("scalar slice valid")
            })
            .collect();
        out_variants.push(one_in);
    }
    Some((cand, out_variants))
}

fn try_shrink_dimension(
    module: &Module,
    inputs: &[TensorValue],
    _target_input: usize,
    _dim: usize,
    new_dim: usize,
) -> Option<(Module, Vec<Vec<TensorValue>>)> {
    // Try uniform dimension reduction of matching global sizes (cleanly preserves DotGeneral/Add/Transpose).
    let old_dim = module.inputs[_target_input].ty.dims()[_dim];
    let mut cand = module.clone();

    for arg in &mut cand.inputs {
        let mut dims = arg.ty.dims().to_vec();
        for d in &mut dims {
            if *d == old_dim {
                *d = new_dim;
            }
        }
        arg.ty = TensorType::new(Shape::new(dims).ok()?, arg.ty.dtype);
    }

    let mut types: BTreeMap<ValueId, TensorType> =
        cand.inputs.iter().map(|a| (a.id, a.ty.clone())).collect();

    for op in &mut cand.ops {
        let mut dims = op.ty.dims().to_vec();
        for d in &mut dims {
            if *d == old_dim {
                *d = new_dim;
            }
        }
        let new_ty = TensorType::new(Shape::new(dims).ok()?, op.ty.dtype);
        if let OpKind::Constant { value } = &mut op.op {
            let new_count = new_ty.shape.checked_num_elements().ok()?;
            *value = resize_literal(value, &op.ty.shape, &new_ty.shape, new_count);
        }
        op.ty = new_ty.clone();
        types.insert(op.result, new_ty);
    }
    verify_module(&cand).ok()?;

    // Slice inputs from prefix [0..new_dim] and suffix [old_dim-new_dim..old_dim].
    let mut variants = Vec::new();
    for from_end in [false, true] {
        let mut sliced_inputs = Vec::with_capacity(inputs.len());
        for (arg, val) in cand.inputs.iter().zip(inputs) {
            sliced_inputs.push(slice_tensor_to_shape(val, &arg.ty.shape, from_end).ok()?);
        }
        variants.push(sliced_inputs);
    }
    Some((cand, variants))
}

fn find_first_edge_index(data: &LiteralData) -> Option<usize> {
    match data {
        LiteralData::F32(v) => v.iter().position(|&b| {
            let f = f32::from_bits(b);
            b == 0x8000_0000 || b == 0x0000_0001 || f.is_nan() || f.is_infinite()
        }),
        LiteralData::F64(v) => v.iter().position(|&b| {
            let f = f64::from_bits(b);
            b == 0x8000_0000_0000_0000 || b == 1 || f.is_nan() || f.is_infinite()
        }),
        _ => None,
    }
}

fn slice_literal_single(data: &LiteralData, idx: usize) -> LiteralData {
    match data {
        LiteralData::F16(v) => LiteralData::F16(vec![v[idx]]),
        LiteralData::BF16(v) => LiteralData::BF16(vec![v[idx]]),
        LiteralData::F32(v) => LiteralData::F32(vec![v[idx]]),
        LiteralData::F64(v) => LiteralData::F64(vec![v[idx]]),
        LiteralData::I32(v) => LiteralData::I32(vec![v[idx]]),
        LiteralData::I64(v) => LiteralData::I64(vec![v[idx]]),
        LiteralData::Bool(v) => LiteralData::Bool(vec![v[idx]]),
    }
}

fn resize_literal(
    data: &LiteralData,
    old_shape: &Shape,
    new_shape: &Shape,
    new_count: usize,
) -> LiteralData {
    slice_tensor_to_shape_data(data, old_shape, new_shape, false)
        .unwrap_or_else(|| repeat_first_literal(data, new_count))
}

fn repeat_first_literal(data: &LiteralData, count: usize) -> LiteralData {
    match data {
        LiteralData::F16(v) => LiteralData::F16(vec![v[0]; count]),
        LiteralData::BF16(v) => LiteralData::BF16(vec![v[0]; count]),
        LiteralData::F32(v) => LiteralData::F32(vec![v[0]; count]),
        LiteralData::F64(v) => LiteralData::F64(vec![v[0]; count]),
        LiteralData::I32(v) => LiteralData::I32(vec![v[0]; count]),
        LiteralData::I64(v) => LiteralData::I64(vec![v[0]; count]),
        LiteralData::Bool(v) => LiteralData::Bool(vec![v[0]; count]),
    }
}

fn slice_tensor_to_shape(
    val: &TensorValue,
    target_shape: &Shape,
    from_end: bool,
) -> Result<TensorValue, IrError> {
    let data = slice_tensor_to_shape_data(&val.data, &val.ty.shape, target_shape, from_end)
        .ok_or_else(|| IrError::InterpError("cannot slice tensor shape".to_string()))?;
    TensorValue::new(TensorType::new(target_shape.clone(), val.ty.dtype), data)
}

fn slice_tensor_to_shape_data(
    data: &LiteralData,
    old_shape: &Shape,
    target_shape: &Shape,
    from_end: bool,
) -> Option<LiteralData> {
    if old_shape.rank() != target_shape.rank() {
        return None;
    }
    let old_dims = old_shape.dims();
    let new_dims = target_shape.dims();
    for (&o, &n) in old_dims.iter().zip(new_dims) {
        if n > o {
            return None;
        }
    }
    let mut old_strides = vec![1usize; old_dims.len()];
    let mut s = 1usize;
    for i in (0..old_dims.len()).rev() {
        old_strides[i] = s;
        s *= old_dims[i];
    }
    let new_elems = target_shape.checked_num_elements().ok()?;
    let mut indices = Vec::with_capacity(new_elems);
    let mut coords = vec![0usize; new_dims.len()];
    for lin in 0..new_elems {
        let mut rem = lin;
        for d in (0..new_dims.len()).rev() {
            coords[d] = rem % new_dims[d];
            rem /= new_dims[d];
        }
        let mut old_lin = 0usize;
        for d in 0..new_dims.len() {
            let offset = if from_end {
                old_dims[d] - new_dims[d]
            } else {
                0
            };
            old_lin += (offset + coords[d]) * old_strides[d];
        }
        indices.push(old_lin);
    }
    Some(match data {
        LiteralData::F16(v) => LiteralData::F16(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::BF16(v) => LiteralData::BF16(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::F32(v) => LiteralData::F32(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::F64(v) => LiteralData::F64(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::I32(v) => LiteralData::I32(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::I64(v) => LiteralData::I64(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::Bool(v) => LiteralData::Bool(indices.iter().map(|&i| v[i]).collect()),
    })
}

fn generate_random_module(rng: &mut SplitMix64, iter: usize) -> (Module, Vec<TensorValue>, bool) {
    let dtype = match rng.next_u64() % 6 {
        0 => DType::F32,
        1 => DType::F64,
        2 => DType::F16,
        3 => DType::BF16,
        4 => DType::I32,
        _ => DType::I64,
    };

    let mesh_mode = rng.next_u64() % 4;
    let mut builder = ModuleBuilder::new(format!("fuzz_{iter}"));
    let mesh_name = "mesh";
    let meshes_axes: Vec<MeshAxis> = match mesh_mode {
        0 => Vec::new(),
        1 => vec![MeshAxis::new("x", 2)],
        2 => vec![MeshAxis::new("x", 4)],
        _ => vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)],
    };
    let has_mesh = !meshes_axes.is_empty();
    if has_mesh {
        builder.add_mesh(SdyMesh::new(mesh_name, meshes_axes.clone()));
    }

    let base_shape = if !has_mesh && (rng.next_u64() % 5 == 0) {
        Shape::scalar()
    } else if rng.next_u64() % 4 == 0 {
        Shape::new(vec![4]).expect("valid 1d")
    } else {
        Shape::new(vec![4, 4]).expect("valid 2d")
    };
    let base_ty = TensorType::new(base_shape.clone(), dtype);

    #[derive(Clone)]
    struct PoolEntry {
        id: ValueId,
        ty: TensorType,
    }

    let mut pool: Vec<PoolEntry> = Vec::new();
    let num_inputs = 2 + ((rng.next_u64() as usize) % 2);
    for _ in 0..num_inputs {
        let sh = if has_mesh {
            random_sharding(rng, mesh_name, &base_shape, &meshes_axes, true)
        } else {
            None
        };
        let id = builder.add_input(base_ty.clone(), sh);
        pool.push(PoolEntry {
            id,
            ty: base_ty.clone(),
        });
    }

    let mut has_sharded_float_reduce = false;
    let num_ops = 4 + ((rng.next_u64() as usize) % 6);
    let mut last_base_id = pool[0].id;

    for step in 0..num_ops {
        let same_ty_ids: Vec<PoolEntry> =
            pool.iter().filter(|e| e.ty == base_ty).cloned().collect();
        let a = &same_ty_ids[(rng.next_u64() as usize) % same_ty_ids.len()];
        let b = &same_ty_ids[(rng.next_u64() as usize) % same_ty_ids.len()];

        let op_choice = rng.next_u64() % 14;
        match op_choice {
            0..=3 => {
                // Binary op
                let kind = rng.next_u64() % 5;
                let op = match kind {
                    0 => OpKind::Add {
                        lhs: a.id,
                        rhs: b.id,
                    },
                    1 => OpKind::Subtract {
                        lhs: a.id,
                        rhs: b.id,
                    },
                    2 => OpKind::Multiply {
                        lhs: a.id,
                        rhs: b.id,
                    },
                    3 => OpKind::Maximum {
                        lhs: a.id,
                        rhs: b.id,
                    },
                    _ => OpKind::Minimum {
                        lhs: a.id,
                        rhs: b.id,
                    },
                };
                let sh = if has_mesh && rng.next_u64() % 2 == 0 {
                    random_sharding(rng, mesh_name, &base_shape, &meshes_axes, false)
                } else {
                    None
                };
                let id = builder.add_op(op, base_ty.clone(), sh);
                last_base_id = id;
                pool.push(PoolEntry {
                    id,
                    ty: base_ty.clone(),
                });
            }
            4..=5 => {
                // Unary op + double negation / abs patterns
                let op = if dtype.is_float() {
                    match rng.next_u64() % 5 {
                        0 => OpKind::Negate { input: a.id },
                        1 => OpKind::Abs { input: a.id },
                        2 => OpKind::Sine { input: a.id },
                        3 => OpKind::Cosine { input: a.id },
                        _ => OpKind::Tanh { input: a.id },
                    }
                } else if rng.next_u64() % 2 == 0 {
                    OpKind::Negate { input: a.id }
                } else {
                    OpKind::Abs { input: a.id }
                };
                let id = builder.add_op(op, base_ty.clone(), None);
                last_base_id = id;
                pool.push(PoolEntry {
                    id,
                    ty: base_ty.clone(),
                });
            }
            6 => {
                // Algebraic edge constant (+0.0, -0.0, 1.0) combined with Add/Sub/Mul
                let kind = rng.next_u64() % 4;
                let count = base_shape.checked_num_elements().expect("valid");
                let lit = match kind {
                    0 => splat_pos_zero(dtype, count),
                    1 => splat_neg_zero(dtype, count),
                    _ => splat_one(dtype, count),
                };
                let c_id = builder.add_op(OpKind::Constant { value: lit }, base_ty.clone(), None);
                let combine = match kind {
                    0 | 1 => {
                        if rng.next_u64() % 2 == 0 {
                            OpKind::Add {
                                lhs: a.id,
                                rhs: c_id,
                            }
                        } else {
                            OpKind::Subtract {
                                lhs: a.id,
                                rhs: c_id,
                            }
                        }
                    }
                    _ => {
                        if rng.next_u64() % 2 == 0 {
                            OpKind::Multiply {
                                lhs: a.id,
                                rhs: c_id,
                            }
                        } else {
                            OpKind::Divide {
                                lhs: a.id,
                                rhs: c_id,
                            }
                        }
                    }
                };
                let id = builder.add_op(combine, base_ty.clone(), None);
                last_base_id = id;
                pool.push(PoolEntry {
                    id,
                    ty: base_ty.clone(),
                });
            }
            7 => {
                // Transpose when rank >= 2
                if base_shape.rank() == 2 {
                    let t_id = builder.add_op(
                        OpKind::Transpose {
                            input: a.id,
                            permutation: vec![1, 0],
                        },
                        base_ty.clone(),
                        None,
                    );
                    last_base_id = t_id;
                    pool.push(PoolEntry {
                        id: t_id,
                        ty: base_ty.clone(),
                    });
                }
            }
            8 => {
                // Reshape roundtrip
                let elems = base_shape.checked_num_elements().expect("valid");
                if elems > 1 {
                    let flat_ty = TensorType::from_dims(vec![elems], dtype).expect("valid");
                    let flat =
                        builder.add_op(OpKind::Reshape { input: a.id }, flat_ty.clone(), None);
                    let back =
                        builder.add_op(OpKind::Reshape { input: flat }, base_ty.clone(), None);
                    last_base_id = back;
                    pool.push(PoolEntry {
                        id: back,
                        ty: base_ty.clone(),
                    });
                }
            }
            9 => {
                // DotGeneral when rank == 2
                if base_shape.rank() == 2 {
                    let dot_id = builder.add_op(
                        OpKind::DotGeneral {
                            lhs: a.id,
                            rhs: b.id,
                            lhs_batching_dims: vec![],
                            rhs_batching_dims: vec![],
                            lhs_contracting_dims: vec![1],
                            rhs_contracting_dims: vec![0],
                        },
                        base_ty.clone(),
                        None,
                    );
                    if has_mesh && dtype.is_float() {
                        has_sharded_float_reduce = true;
                    }
                    last_base_id = dot_id;
                    pool.push(PoolEntry {
                        id: dot_id,
                        ty: base_ty.clone(),
                    });
                }
            }
            10 => {
                // Reduce + BroadcastInDim back to base_shape when rank >= 1
                if base_shape.rank() >= 1 {
                    let red_dim = (rng.next_u64() as usize) % base_shape.rank();
                    let kind = match rng.next_u64() % 4 {
                        0 => ReduceKind::Add,
                        1 => ReduceKind::Multiply,
                        2 => ReduceKind::Maximum,
                        _ => ReduceKind::Minimum,
                    };
                    let red_dims: Vec<usize> = base_shape
                        .dims()
                        .iter()
                        .enumerate()
                        .filter_map(|(d, &sz)| (d != red_dim).then_some(sz))
                        .collect();
                    let red_ty = TensorType::from_dims(red_dims, dtype).expect("valid");
                    let red_id = builder.add_op(
                        OpKind::Reduce {
                            input: a.id,
                            dimensions: vec![red_dim],
                            kind,
                        },
                        red_ty,
                        None,
                    );
                    if has_mesh
                        && dtype.is_float()
                        && matches!(kind, ReduceKind::Add | ReduceKind::Multiply)
                    {
                        has_sharded_float_reduce = true;
                    }
                    let bcast_dims: Vec<usize> =
                        (0..base_shape.rank()).filter(|&d| d != red_dim).collect();
                    let b_id = builder.add_op(
                        OpKind::BroadcastInDim {
                            input: red_id,
                            broadcast_dimensions: bcast_dims,
                        },
                        base_ty.clone(),
                        None,
                    );
                    last_base_id = b_id;
                    pool.push(PoolEntry {
                        id: b_id,
                        ty: base_ty.clone(),
                    });
                }
            }
            11 => {
                // Shardy constraint / reshard / all-gather / reduce-scatter when mesh present
                if has_mesh {
                    let sh = random_sharding(rng, mesh_name, &base_shape, &meshes_axes, true)
                        .expect("non-empty mesh");
                    let c_id = builder.add_op(
                        OpKind::SdyShardingConstraint {
                            input: a.id,
                            sharding: sh.clone(),
                        },
                        base_ty.clone(),
                        Some(sh.clone()),
                    );
                    if base_shape.rank() >= 1 && !sh.dim_shardings[0].axes.is_empty() {
                        let axes_to_gather = sh.dim_shardings[0].axes.clone();
                        let mut gathered_sh = sh.clone();
                        gathered_sh.dim_shardings[0].axes.clear();
                        let ag_id = builder.add_op(
                            OpKind::SdyAllGather {
                                input: c_id,
                                gather_dim: 0,
                                axes: axes_to_gather,
                            },
                            base_ty.clone(),
                            Some(gathered_sh),
                        );
                        last_base_id = ag_id;
                        pool.push(PoolEntry {
                            id: ag_id,
                            ty: base_ty.clone(),
                        });
                    } else {
                        last_base_id = c_id;
                        pool.push(PoolEntry {
                            id: c_id,
                            ty: base_ty.clone(),
                        });
                    }
                }
            }
            12 => {
                // Sharding-sensitive CSE duplicate pair + DCE dead op
                if has_mesh && base_shape.rank() == 2 {
                    let sh1 = TensorSharding::new(
                        mesh_name,
                        vec![
                            DimSharding::closed(vec![meshes_axes[0].name.clone()]),
                            DimSharding::replicated(),
                        ],
                    );
                    let sh2 = TensorSharding::replicated(mesh_name, 2);
                    let d1 = builder.add_op(
                        OpKind::Add {
                            lhs: a.id,
                            rhs: b.id,
                        },
                        base_ty.clone(),
                        Some(sh1.clone()),
                    );
                    let d2 = builder.add_op(
                        OpKind::Add {
                            lhs: a.id,
                            rhs: b.id,
                        },
                        base_ty.clone(),
                        Some(sh2),
                    );
                    let _dead =
                        builder.add_op(OpKind::Negate { input: d1 }, base_ty.clone(), Some(sh1));
                    let sum =
                        builder.add_op(OpKind::Add { lhs: d1, rhs: d2 }, base_ty.clone(), None);
                    last_base_id = sum;
                    pool.push(PoolEntry {
                        id: sum,
                        ty: base_ty.clone(),
                    });
                }
            }
            _ => {
                // Convert roundtrip through wider/boolean type when step is odd
                if step % 2 == 1 {
                    let mid_dt = if dtype.is_float() {
                        DType::F64
                    } else {
                        DType::I64
                    };
                    let mid_ty = TensorType::new(base_shape.clone(), mid_dt);
                    let up = builder.add_op(OpKind::Convert { input: a.id }, mid_ty, None);
                    let back = builder.add_op(OpKind::Convert { input: up }, base_ty.clone(), None);
                    last_base_id = back;
                    pool.push(PoolEntry {
                        id: back,
                        ty: base_ty.clone(),
                    });
                }
            }
        }
    }

    let module = builder.finish(vec![last_base_id]);

    let inputs = (0..num_inputs)
        .map(|_| {
            generate_tensor_input(rng, &base_ty, has_sharded_float_reduce)
                .expect("generated input matches type")
        })
        .collect();

    (module, inputs, has_sharded_float_reduce)
}

fn random_sharding(
    rng: &mut SplitMix64,
    mesh_name: &str,
    shape: &Shape,
    axes: &[MeshAxis],
    closed: bool,
) -> Option<TensorSharding> {
    if axes.is_empty() {
        return None;
    }
    let mut dim_shardings = Vec::with_capacity(shape.rank());
    let mut used = BTreeSet::new();
    for &dim_sz in shape.dims() {
        let mut chosen = Vec::new();
        if rng.next_u64() % 2 == 0 {
            let ax = &axes[(rng.next_u64() as usize) % axes.len()];
            if !used.contains(&ax.name) && dim_sz % ax.size == 0 {
                used.insert(ax.name.clone());
                chosen.push(ax.name.clone());
            }
        }
        dim_shardings.push(DimSharding {
            axes: chosen,
            is_closed: closed || rng.next_u64() % 2 == 0,
        });
    }
    Some(TensorSharding::new(mesh_name, dim_shardings))
}

fn splat_pos_zero(dtype: DType, count: usize) -> LiteralData {
    match dtype {
        DType::F16 => LiteralData::F16(vec![0x0000; count]),
        DType::BF16 => LiteralData::BF16(vec![0x0000; count]),
        DType::F32 => LiteralData::F32(vec![0x0000_0000; count]),
        DType::F64 => LiteralData::F64(vec![0x0000_0000_0000_0000; count]),
        DType::I32 => LiteralData::I32(vec![0; count]),
        DType::I64 => LiteralData::I64(vec![0; count]),
        DType::Bool => LiteralData::Bool(vec![0; count]),
    }
}

fn splat_neg_zero(dtype: DType, count: usize) -> LiteralData {
    match dtype {
        DType::F16 => LiteralData::F16(vec![0x8000; count]),
        DType::BF16 => LiteralData::BF16(vec![0x8000; count]),
        DType::F32 => LiteralData::F32(vec![0x8000_0000; count]),
        DType::F64 => LiteralData::F64(vec![0x8000_0000_0000_0000; count]),
        DType::I32 => LiteralData::I32(vec![0; count]),
        DType::I64 => LiteralData::I64(vec![0; count]),
        DType::Bool => LiteralData::Bool(vec![0; count]),
    }
}

fn splat_one(dtype: DType, count: usize) -> LiteralData {
    match dtype {
        DType::F16 => LiteralData::F16(vec![0x3c00; count]),
        DType::BF16 => LiteralData::BF16(vec![0x3f80; count]),
        DType::F32 => LiteralData::F32(vec![1.0_f32.to_bits(); count]),
        DType::F64 => LiteralData::F64(vec![1.0_f64.to_bits(); count]),
        DType::I32 => LiteralData::I32(vec![1; count]),
        DType::I64 => LiteralData::I64(vec![1; count]),
        DType::Bool => LiteralData::Bool(vec![1; count]),
    }
}

fn generate_tensor_input(
    rng: &mut SplitMix64,
    ty: &TensorType,
    bounded_finite_for_sharded_reduce: bool,
) -> Result<TensorValue, IrError> {
    let count = ty.shape.checked_num_elements()?;
    let data = match ty.dtype {
        DType::F32 => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let v = if bounded_finite_for_sharded_reduce {
                    sample_bounded_edge_f32(rng)
                } else {
                    rng.next_edge_f32()
                };
                vals.push(v.to_bits());
            }
            LiteralData::F32(vals)
        }
        DType::F64 => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let v = if bounded_finite_for_sharded_reduce {
                    f64::from(sample_bounded_edge_f32(rng))
                } else {
                    match rng.next_u64() & 0x0f {
                        0 => 0.0_f64,
                        1 => -0.0_f64,
                        2 => f64::from_bits(1),
                        3 => -f64::from_bits(1),
                        4 => f64::INFINITY,
                        5 => f64::NEG_INFINITY,
                        6 => f64::NAN,
                        7 => f64::MAX,
                        8 => -f64::MAX,
                        _ => f64::from(rng.next_f32_range(-100.0, 100.0)),
                    }
                };
                vals.push(v.to_bits());
            }
            LiteralData::F64(vals)
        }
        DType::F16 => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let v = if bounded_finite_for_sharded_reduce {
                    sample_bounded_edge_f32(rng)
                } else {
                    rng.next_edge_f32()
                };
                vals.push(f32_to_f16_bits_rne(v));
            }
            LiteralData::F16(vals)
        }
        DType::BF16 => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let v = if bounded_finite_for_sharded_reduce {
                    sample_bounded_edge_f32(rng)
                } else {
                    rng.next_edge_f32()
                };
                vals.push(xlaxiom_core::f32_to_bf16_bits_rne(v));
            }
            LiteralData::BF16(vals)
        }
        DType::I32 => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let v = match rng.next_u64() & 0x07 {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    3 => i32::MAX,
                    4 => i32::MIN,
                    _ => ((rng.next_u64() % 201) as i32) - 100,
                };
                vals.push(v);
            }
            LiteralData::I32(vals)
        }
        DType::I64 => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let v = match rng.next_u64() & 0x07 {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    3 => i64::MAX,
                    4 => i64::MIN,
                    _ => ((rng.next_u64() % 201) as i64) - 100,
                };
                vals.push(v);
            }
            LiteralData::I64(vals)
        }
        DType::Bool => {
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                vals.push((rng.next_u64() & 1) as u8);
            }
            LiteralData::Bool(vals)
        }
    };
    TensorValue::new(ty.clone(), data)
}

fn sample_bounded_edge_f32(rng: &mut SplitMix64) -> f32 {
    match rng.next_u64() & 0x0f {
        0 => 0.0_f32,
        1 => -0.0_f32,
        2 => f32::from_bits(1),
        3 => -f32::from_bits(1),
        4 => 1.0_f32,
        5 => -1.0_f32,
        6 => 0.25_f32,
        7 => -0.25_f32,
        8 => {
            if (rng.next_u64() & 0x1f) == 0 {
                f32::NAN
            } else {
                2.0_f32
            }
        }
        _ => {
            let step = ((rng.next_u64() % 33) as i32) - 16;
            (step as f32) * 0.25_f32
        }
    }
}
