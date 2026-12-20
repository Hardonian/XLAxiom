// SPDX-License-Identifier: Apache-2.0

//! Permanent minimal regression seeds and soundness falsifiers for `xlaxiom-ir`.

#![forbid(unsafe_code)]

use xlaxiom_core::{DType, Shape};
use xlaxiom_ir::{
    compare_outputs, emit_mlir, eval_reference, eval_spmd, f16_bits_to_f32, f32_to_f16_bits_rne,
    minimize_counterexample, parse_mlir, run_differential_fuzz, run_mutation_sharpness_checks,
    run_passes, verify_module, CommonSubexpressionEliminationPass, CompilerPass,
    DeadCodeEliminationPass, DimSharding, FuzzConfig, Ieee754SafeAlgebraicSimplifyPass, IrError,
    LiteralData, MeshAxis, Module, ModuleBuilder, OpKind, Operation, ReduceKind, SdyMesh,
    ShardyPropagationAndCollectivePass, TensorSharding, TensorType, TensorValue,
    UnsafeFastMathMutationPass, ValueId,
};

#[test]
fn seed_neg_zero_ieee754_safety() {
    // x + (+0.0) MUST NOT simplify to x because (-0.0) + (+0.0) == +0.0 != -0.0.
    let mut b = ModuleBuilder::new("seed_neg_zero");
    let ty = TensorType::scalar(DType::F32);
    let x = b.add_input(ty.clone(), None);
    let pos_zero = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![0x0000_0000]),
        },
        ty.clone(),
        None,
    );
    let neg_zero = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![0x8000_0000]),
        },
        ty.clone(),
        None,
    );
    let add_pos_zero = b.add_op(
        OpKind::Add {
            lhs: x,
            rhs: pos_zero,
        },
        ty.clone(),
        None,
    );
    let add_neg_zero = b.add_op(
        OpKind::Add {
            lhs: x,
            rhs: neg_zero,
        },
        ty.clone(),
        None,
    );
    let mul_pos_zero = b.add_op(
        OpKind::Multiply {
            lhs: x,
            rhs: pos_zero,
        },
        ty.clone(),
        None,
    );
    let sub_pos_zero = b.add_op(
        OpKind::Subtract {
            lhs: x,
            rhs: pos_zero,
        },
        ty,
        None,
    );
    let module = b.finish(vec![add_pos_zero, add_neg_zero, mul_pos_zero, sub_pos_zero]);

    // Verify MLIR roundtrip preserves exact -0.0 / +0.0 bit constants.
    let mlir1 = emit_mlir(&module);
    let parsed = parse_mlir(&mlir1).expect("valid MLIR");
    assert_eq!(emit_mlir(&parsed), mlir1);
    assert!(mlir1.contains("0x80000000"));

    let safe = Ieee754SafeAlgebraicSimplifyPass::new();
    let dce = DeadCodeEliminationPass::new();
    let opt = run_passes(&module, &[&safe, &dce]).expect("safe simplify succeeds");

    // Refuses x + +0.0 -> x and x * +0.0 -> 0.0, while safely simplifying x + -0.0 -> x and x - +0.0 -> x.
    assert!(opt.ops.iter().any(|op| matches!(op.op, OpKind::Add { .. })));
    assert!(opt
        .ops
        .iter()
        .any(|op| matches!(op.op, OpKind::Multiply { .. })));
    assert!(!opt
        .ops
        .iter()
        .any(|op| matches!(op.op, OpKind::Subtract { .. })));

    let input_neg_zero = [TensorValue::from_f32_bits(vec![], vec![0x8000_0000]).unwrap()];
    let ref_orig = eval_reference(&module, &input_neg_zero).unwrap();
    let ref_opt = eval_reference(&opt, &input_neg_zero).unwrap();
    compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();

    // Check exact IEEE-754 sign bits of all 4 outputs:
    assert_eq!(ref_opt[0].as_f32_bits().unwrap(), &[0x0000_0000]); // (-0.0) + (+0.0) = +0.0
    assert_eq!(ref_opt[1].as_f32_bits().unwrap(), &[0x8000_0000]); // (-0.0) + (-0.0) = -0.0
    assert_eq!(ref_opt[2].as_f32_bits().unwrap(), &[0x8000_0000]); // (-0.0) * (+0.0) = -0.0
    assert_eq!(ref_opt[3].as_f32_bits().unwrap(), &[0x8000_0000]); // (-0.0) - (+0.0) = -0.0

    // Negative check: UnsafeFastMathMutationPass MUST fail on (-0.0) + (+0.0).
    let unsafe_pass = UnsafeFastMathMutationPass::new();
    let mutant = run_passes(&module, &[&unsafe_pass, &dce]).unwrap();
    let ref_mutant = eval_reference(&mutant, &input_neg_zero).unwrap();
    assert!(compare_outputs(&ref_orig, &ref_mutant, 0, true).is_err());
}

#[test]
fn seed_quiet_nan_preserved() {
    let custom_qnan_bits: u32 = 0x7fc0_1234;
    let mut b = ModuleBuilder::new("seed_quiet_nan");
    let ty = TensorType::from_dims(vec![2], DType::F32).unwrap();
    let x = b.add_input(ty.clone(), None);
    let qnan = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![f32::NAN.to_bits(), custom_qnan_bits]),
        },
        ty.clone(),
        None,
    );
    let zero = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![0.0_f32.to_bits(); 2]),
        },
        ty.clone(),
        None,
    );
    let one = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![1.0_f32.to_bits(); 2]),
        },
        ty.clone(),
        None,
    );
    let mul_zero = b.add_op(OpKind::Multiply { lhs: x, rhs: zero }, ty.clone(), None);
    let mul_one = b.add_op(
        OpKind::Multiply {
            lhs: qnan,
            rhs: one,
        },
        ty.clone(),
        None,
    );
    let sub_self = b.add_op(OpKind::Subtract { lhs: x, rhs: x }, ty.clone(), None);
    let max_nan = b.add_op(OpKind::Maximum { lhs: x, rhs: one }, ty, None);
    let module = b.finish(vec![mul_zero, mul_one, sub_self, max_nan]);

    let mlir1 = emit_mlir(&module);
    let parsed = parse_mlir(&mlir1).unwrap();
    assert_eq!(emit_mlir(&parsed), mlir1);
    assert!(mlir1.contains("0x7fc01234"));

    let safe = Ieee754SafeAlgebraicSimplifyPass::new();
    let cse = CommonSubexpressionEliminationPass::new();
    let dce = DeadCodeEliminationPass::new();
    let opt = run_passes(&module, &[&safe, &cse, &dce]).unwrap();

    let ins = [
        TensorValue::from_f32_bits(vec![2], vec![f32::NAN.to_bits(), custom_qnan_bits]).unwrap(),
    ];
    let ref_orig = eval_reference(&module, &ins).unwrap();
    let ref_opt = eval_reference(&opt, &ins).unwrap();
    let spmd_opt = eval_spmd(&opt, &ins).unwrap();
    compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
    compare_outputs(&ref_opt, &spmd_opt.global_outputs, 0, true).unwrap();

    for out in &ref_opt {
        for &bits in out.as_f32_bits().unwrap() {
            assert!(
                f32::from_bits(bits).is_nan(),
                "expected NaN, got 0x{bits:08x}"
            );
        }
    }
    // Constant qnan * 1.0 simplified directly to qnan preserving exact payload 0x7fc0_1234.
    assert_eq!(ref_opt[1].as_f32_bits().unwrap()[1], custom_qnan_bits);
}

#[test]
fn seed_subnormal_f32_min_preserved() {
    let subnormal_bits: u32 = 1; // f32::from_bits(1)
    let neg_subnormal_bits: u32 = 0x8000_0001; // -f32::from_bits(1)

    let mut b = ModuleBuilder::new("seed_subnormal");
    let ty = TensorType::from_dims(vec![2], DType::F32).unwrap();
    let x = b.add_input(ty.clone(), None);
    let neg_zero = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![0x8000_0000; 2]),
        },
        ty.clone(),
        None,
    );
    let one = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![1.0_f32.to_bits(); 2]),
        },
        ty.clone(),
        None,
    );
    let sub_const = b.add_op(
        OpKind::Constant {
            value: LiteralData::F32(vec![subnormal_bits, neg_subnormal_bits]),
        },
        ty.clone(),
        None,
    );
    let n1 = b.add_op(OpKind::Negate { input: x }, ty.clone(), None);
    let n2 = b.add_op(OpKind::Negate { input: n1 }, ty.clone(), None);
    let add_nz = b.add_op(
        OpKind::Add {
            lhs: n2,
            rhs: neg_zero,
        },
        ty.clone(),
        None,
    );
    let mul_one = b.add_op(
        OpKind::Multiply {
            lhs: add_nz,
            rhs: one,
        },
        ty.clone(),
        None,
    );
    let sum = b.add_op(
        OpKind::Add {
            lhs: mul_one,
            rhs: sub_const,
        },
        ty,
        None,
    );
    let module = b.finish(vec![mul_one, sum]);

    let mlir1 = emit_mlir(&module);
    assert!(mlir1.contains("0x00000001"));
    assert!(mlir1.contains("0x80000001"));
    let parsed = parse_mlir(&mlir1).unwrap();
    assert_eq!(emit_mlir(&parsed), mlir1);

    let safe = Ieee754SafeAlgebraicSimplifyPass::new();
    let dce = DeadCodeEliminationPass::new();
    let opt = run_passes(&module, &[&safe, &dce]).unwrap();

    let ins =
        [TensorValue::from_f32_bits(vec![2], vec![subnormal_bits, neg_subnormal_bits]).unwrap()];
    let ref_orig = eval_reference(&module, &ins).unwrap();
    let ref_opt = eval_reference(&opt, &ins).unwrap();
    let spmd_opt = eval_spmd(&opt, &ins).unwrap();
    compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
    compare_outputs(&ref_opt, &spmd_opt.global_outputs, 0, true).unwrap();

    assert_eq!(
        ref_opt[0].as_f32_bits().unwrap(),
        &[subnormal_bits, neg_subnormal_bits]
    );
    assert_eq!(ref_opt[1].as_f32_bits().unwrap(), &[2, 0x8000_0002]);
}

#[test]
fn seed_2x2_shardy_dot_general_all_reduce() {
    check_dot_mesh(2, 2);
}

#[test]
fn asymmetric_dot_meshes() {
    check_dot_mesh(1, 4);
    check_dot_mesh(4, 2);
    check_dot_mesh(2, 4);
}

fn check_dot_mesh(rows: usize, cols: usize) {
    let mesh = SdyMesh::new(
        "mesh",
        vec![MeshAxis::new("x", rows), MeshAxis::new("y", cols)],
    );
    let mut b = ModuleBuilder::new("seed_2x2_dot_allreduce");
    b.add_mesh(mesh);

    let ty = TensorType::from_dims(vec![4, 4], DType::F32).unwrap();
    let sh_a = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["x".to_string()]),
            DimSharding::closed(vec!["y".to_string()]),
        ],
    );
    let sh_b = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["y".to_string()]),
            DimSharding::replicated(),
        ],
    );
    let a = b.add_input(ty.clone(), Some(sh_a));
    let b_in = b.add_input(ty.clone(), Some(sh_b));
    let dot = b.add_op(
        OpKind::DotGeneral {
            lhs: a,
            rhs: b_in,
            lhs_batching_dims: vec![],
            rhs_batching_dims: vec![],
            lhs_contracting_dims: vec![1],
            rhs_contracting_dims: vec![0],
        },
        ty,
        None,
    );
    let module = b.finish(vec![dot]);

    let shardy = ShardyPropagationAndCollectivePass::new();
    let dce = DeadCodeEliminationPass::new();
    let lowered = run_passes(&module, &[&shardy, &dce]).unwrap();

    // Verify SdyAllReduce along axis "y" was emitted.
    assert!(lowered.ops.iter().any(|op| matches!(
        &op.op,
        OpKind::SdyAllReduce { axes, kind: ReduceKind::Add, .. } if axes == &vec!["y".to_string()]
    )));

    let mlir1 = emit_mlir(&lowered);
    assert!(mlir1.contains("sdy.all_reduce"));
    assert_eq!(emit_mlir(&parse_mlir(&mlir1).unwrap()), mlir1);

    let a_vals: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let b_vals: Vec<f32> = (1..=16).map(|i| (17 - i) as f32).collect();
    let inputs = [
        TensorValue::from_f32(vec![4, 4], a_vals).unwrap(),
        TensorValue::from_f32(vec![4, 4], b_vals).unwrap(),
    ];

    let ref_out = eval_reference(&module, &inputs).unwrap();
    let spmd_out = eval_spmd(&lowered, &inputs).unwrap();
    assert!(!spmd_out.has_unreduced_output);
    assert!(!spmd_out.has_replica_divergence);
    assert_eq!(spmd_out.device_outputs.len(), rows * cols);
    compare_outputs(&ref_out, &spmd_out.global_outputs, 0, true).unwrap();

    // Negative check: mutant pass omitting SdyAllReduce MUST be caught by SPMD evaluation.
    let mutant = ShardyPropagationAndCollectivePass::with_omitted_all_reduce_mutation();
    let bad = run_passes(&module, &[&mutant]).unwrap();
    let bad_spmd = eval_spmd(&bad, &inputs).unwrap();
    assert!(bad_spmd.has_unreduced_output);
    assert!(bad_spmd.has_replica_divergence);
    assert!(compare_outputs(&ref_out, &bad_spmd.global_outputs, 0, true).is_err());
}

#[test]
fn seed_transposed_sharding() {
    let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)]);
    let mut b = ModuleBuilder::new("seed_transposed_sharding");
    b.add_mesh(mesh);

    let in_ty = TensorType::from_dims(vec![4, 6], DType::F32).unwrap();
    let out_ty = TensorType::from_dims(vec![6, 4], DType::F32).unwrap();
    let in_sh = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["x".to_string()]),
            DimSharding::closed(vec!["y".to_string()]),
        ],
    );
    let x = b.add_input(in_ty, Some(in_sh));
    let t = b.add_op(
        OpKind::Transpose {
            input: x,
            permutation: vec![1, 0],
        },
        out_ty,
        None,
    );
    let module = b.finish(vec![t]);

    let shardy = ShardyPropagationAndCollectivePass::new();
    let lowered = run_passes(&module, &[&shardy]).unwrap();

    // No SdyReshard needed; transposed sharding must be [{"y"}, {"x"}].
    assert!(!lowered
        .ops
        .iter()
        .any(|op| matches!(op.op, OpKind::SdyReshard { .. })));
    let out_sharding = lowered.ops[0].sharding.as_ref().unwrap();
    assert_eq!(out_sharding.dim_shardings[0].axes, vec!["y".to_string()]);
    assert_eq!(out_sharding.dim_shardings[1].axes, vec!["x".to_string()]);

    let vals: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let inputs = [TensorValue::from_f32(vec![4, 6], vals).unwrap()];
    let ref_out = eval_reference(&module, &inputs).unwrap();
    let spmd_out = eval_spmd(&lowered, &inputs).unwrap();
    assert!(!spmd_out.has_replica_divergence);
    compare_outputs(&ref_out, &spmd_out.global_outputs, 0, true).unwrap();

    // Verify per-device shard shape is [3, 2] on all 4 devices.
    for dev_outs in &spmd_out.device_outputs {
        assert_eq!(dev_outs[0].ty.dims(), &[3, 2]);
    }
}

#[test]
fn seed_sharding_sensitive_cse() {
    let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)]);
    let mut b = ModuleBuilder::new("seed_sharding_sensitive_cse");
    b.add_mesh(mesh);

    let ty = TensorType::from_dims(vec![4, 4], DType::F32).unwrap();
    let sh_x = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["x".to_string()]),
            DimSharding::replicated(),
        ],
    );
    let sh_y = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::replicated(),
            DimSharding::closed(vec!["y".to_string()]),
        ],
    );

    let a = b.add_input(ty.clone(), Some(sh_x.clone()));
    let c = b.add_input(ty.clone(), Some(sh_x.clone()));

    // add_1 and add_3 share IDENTICAL sharding sh_x -> MUST deduplicate via CSE.
    // add_2 has DIFFERENT sharding sh_y -> MUST NOT merge with add_1!
    let add_1 = b.add_op(
        OpKind::Add { lhs: a, rhs: c },
        ty.clone(),
        Some(sh_x.clone()),
    );
    let add_2 = b.add_op(
        OpKind::Add { lhs: a, rhs: c },
        ty.clone(),
        Some(sh_y.clone()),
    );
    let add_3 = b.add_op(OpKind::Add { lhs: a, rhs: c }, ty, Some(sh_x.clone()));
    let module = b.finish(vec![add_1, add_2, add_3]);

    let cse = CommonSubexpressionEliminationPass::new();
    let opt = cse.run(&module).unwrap();

    assert_eq!(
        opt.ops.len(),
        2,
        "add_3 should fold into add_1, while add_2 stays distinct"
    );
    assert_eq!(opt.outputs[0], opt.outputs[2]);
    assert_ne!(opt.outputs[0], opt.outputs[1]);
    assert_eq!(opt.ops[0].sharding.as_ref(), Some(&sh_x));
    assert_eq!(opt.ops[1].sharding.as_ref(), Some(&sh_y));

    let mlir1 = emit_mlir(&opt);
    assert_eq!(emit_mlir(&parse_mlir(&mlir1).unwrap()), mlir1);
}

#[test]
fn verifier_rejects_invalid_ssa_shapes_and_shardy_contracts() {
    let ty = TensorType::from_dims(vec![2, 3], DType::F32).unwrap();

    // 1. Non-dominated (forward) use.
    let forward_mod = Module {
        name: "bad_dom".to_string(),
        meshes: vec![],
        inputs: vec![],
        ops: vec![
            Operation {
                result: ValueId(0),
                op: OpKind::Negate { input: ValueId(1) },
                ty: ty.clone(),
                sharding: None,
            },
            Operation {
                result: ValueId(1),
                op: OpKind::Constant {
                    value: LiteralData::from_f32_slice(&[1.0; 6]),
                },
                ty: ty.clone(),
                sharding: None,
            },
        ],
        outputs: vec![ValueId(0)],
    };
    assert!(matches!(
        verify_module(&forward_mod),
        Err(IrError::NonDominatedUse { .. })
    ));

    // 2. Duplicate SSA ValueId.
    let mut b = ModuleBuilder::new("dup_ssa");
    let a = b.add_input(ty.clone(), None);
    let mut dup_mod = b.finish(vec![a]);
    dup_mod.ops.push(Operation {
        result: a,
        op: OpKind::Constant {
            value: LiteralData::from_f32_slice(&[1.0; 6]),
        },
        ty: ty.clone(),
        sharding: None,
    });
    assert!(matches!(
        verify_module(&dup_mod),
        Err(IrError::DuplicateValueId(_))
    ));

    // 3. Transpose non-bijection.
    let mut bt = ModuleBuilder::new("bad_transpose");
    let tx = bt.add_input(ty.clone(), None);
    let bad_t = bt.add_op(
        OpKind::Transpose {
            input: tx,
            permutation: vec![0, 0],
        },
        ty.clone(),
        None,
    );
    assert!(matches!(
        verify_module(&bt.finish(vec![bad_t])),
        Err(IrError::InvalidTranspose { .. })
    ));

    // 4. DotGeneral rank-2 contracting dimension mismatch.
    let mut bd = ModuleBuilder::new("bad_dot");
    let lhs = bd.add_input(TensorType::from_dims(vec![2, 3], DType::F32).unwrap(), None);
    let rhs = bd.add_input(TensorType::from_dims(vec![4, 5], DType::F32).unwrap(), None);
    let bad_dot = bd.add_op(
        OpKind::DotGeneral {
            lhs,
            rhs,
            lhs_batching_dims: vec![],
            rhs_batching_dims: vec![],
            lhs_contracting_dims: vec![1],
            rhs_contracting_dims: vec![0],
        },
        TensorType::from_dims(vec![2, 5], DType::F32).unwrap(),
        None,
    );
    assert!(matches!(
        verify_module(&bd.finish(vec![bad_dot])),
        Err(IrError::InvalidDotGeneral { .. })
    ));

    // 5. Reshape element count mismatch.
    let mut br = ModuleBuilder::new("bad_reshape");
    let rx = br.add_input(ty, None);
    let bad_r = br.add_op(
        OpKind::Reshape { input: rx },
        TensorType::from_dims(vec![7], DType::F32).unwrap(),
        None,
    );
    assert!(matches!(
        verify_module(&br.finish(vec![bad_r])),
        Err(IrError::InvalidReshape { .. })
    ));

    // 6. Shardy axis exclusivity violation & non-divisible dimension.
    let mesh = SdyMesh::new("m", vec![MeshAxis::new("x", 2)]);
    let mut bs1 = ModuleBuilder::new("bad_axis_excl");
    bs1.add_mesh(mesh.clone());
    let sx1 = bs1.add_input(
        TensorType::from_dims(vec![4, 4], DType::F32).unwrap(),
        Some(TensorSharding::new(
            "m",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::closed(vec!["x".to_string()]),
            ],
        )),
    );
    assert!(matches!(
        verify_module(&bs1.finish(vec![sx1])),
        Err(IrError::DuplicateAxisInSharding { .. })
    ));

    let mut bs2 = ModuleBuilder::new("bad_div");
    bs2.add_mesh(mesh);
    let sx2 = bs2.add_input(
        TensorType::from_dims(vec![3, 4], DType::F32).unwrap(),
        Some(TensorSharding::new(
            "m",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::replicated(),
            ],
        )),
    );
    assert!(matches!(
        verify_module(&bs2.finish(vec![sx2])),
        Err(IrError::DimensionNotDivisible { .. })
    ));
}

#[test]
fn f16_rne_rounding_and_specials() {
    assert_eq!(f32_to_f16_bits_rne(0.0_f32), 0x0000);
    assert_eq!(f32_to_f16_bits_rne(-0.0_f32), 0x8000);
    assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);

    // Subnormal half-way tie-to-even at 2^-25 -> 0x0000; just above -> 0x0001.
    let half_smallest_subnormal = f32::from_bits((127 - 25) << 23);
    assert_eq!(f32_to_f16_bits_rne(half_smallest_subnormal), 0x0000);
    let above_half = f32::from_bits(((127 - 25) << 23) + 1);
    assert_eq!(f32_to_f16_bits_rne(above_half), 0x0001);
    assert_eq!(f16_bits_to_f32(0x0001), 2.0_f32.powi(-24));

    // Normal tie-to-even at 1.0 + 2^-11 (even LSB -> 1.0 = 0x3c00).
    let tie_even = 1.0_f32 + 2.0_f32.powi(-11);
    assert_eq!(f32_to_f16_bits_rne(tie_even), 0x3c00);
    // Odd LSB tie at (1.0 + 2^-10) + 2^-11 -> rounds up to 0x3c02.
    let tie_odd = 1.0_f32 + 2.0_f32.powi(-10) + 2.0_f32.powi(-11);
    assert_eq!(f32_to_f16_bits_rne(tie_odd), 0x3c02);

    // Quiet NaN & Inf.
    assert_eq!(f32_to_f16_bits_rne(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16_bits_rne(f32::NEG_INFINITY), 0xfc00);
    let qnan = f32_to_f16_bits_rne(f32::from_bits(0x7f80_0001));
    assert!(f16_bits_to_f32(qnan).is_nan());
}

#[test]
fn parse_mlir_strictly_rejects_corrupted_text() {
    let mut b = ModuleBuilder::new("strict_mlir");
    let ty = TensorType::new(Shape::new(vec![2]).unwrap(), DType::F32);
    let x = b.add_input(ty.clone(), None);
    let y = b.add_op(OpKind::Negate { input: x }, ty, None);
    let m = b.finish(vec![y]);
    let canonical = emit_mlir(&m);
    assert_eq!(emit_mlir(&parse_mlir(&canonical).unwrap()), canonical);

    let trailing = format!("{canonical}\nextra_garbage");
    assert!(matches!(
        parse_mlir(&trailing),
        Err(IrError::MlirParseError { .. })
    ));

    let bad_op = canonical.replace("stablehlo.negate", "stablehlo.bogus");
    assert!(matches!(
        parse_mlir(&bad_op),
        Err(IrError::MlirParseError { .. })
    ));
}

#[test]
fn differential_fuzz_rejects_empty_run() {
    assert!(matches!(run_differential_fuzz(&FuzzConfig {
        iterations: 0,
        seed: 42,
    }), Err(IrError::FuzzFailure(message)) if message.contains("iterations")));
}

#[test]
fn differential_fuzz_and_mutation_sharpness_smoke() {
    let report = run_differential_fuzz(&FuzzConfig {
        iterations: 500,
        seed: 0x1234_5678_9abc_def0,
    })
    .expect("500-iter differential fuzz smoke test must pass");
    assert_eq!(report.iterations_completed, 500);
    assert_eq!(report.mlir_roundtrips_verified, 1000);
    assert_eq!(report.passes_verified, 500);
    assert_eq!(report.spmd_executions_verified, 500);

    let sharpness = run_mutation_sharpness_checks().expect("mutation sharpness checks pass");
    assert!(sharpness.fast_math_caught);
    assert!(sharpness.fast_math_min_ops <= 2);
    assert_eq!(sharpness.fast_math_min_elems, 1);
    assert!(sharpness.omitted_all_reduce_caught);
    assert_eq!(sharpness.omitted_all_reduce_min_ops, 1);
    assert!(sharpness.omitted_all_reduce_min_elems <= 8);

    // Also verify delta-minimizer directly keeps non-failing modules unchanged.
    let mut b = ModuleBuilder::new("no_fail");
    let ty = TensorType::scalar(DType::F32);
    let x = b.add_input(ty.clone(), None);
    let y = b.add_op(OpKind::Negate { input: x }, ty, None);
    let m = b.finish(vec![y]);
    let ins = [TensorValue::from_f32(vec![], vec![1.0]).unwrap()];
    let same_m = m.clone();
    let (res_m, res_in) = minimize_counterexample(&m, &ins, |_, _| false);
    assert_eq!(res_m, same_m);
    assert_eq!(res_in, ins);
}

#[test]
fn shardy_all_gather_and_reduce_scatter_roundtrip_and_spmd() {
    let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)]);
    let mut b = ModuleBuilder::new("shardy_collectives");
    b.add_mesh(mesh);

    let ty = TensorType::from_dims(vec![4, 4], DType::F32).unwrap();
    let sh_x_rep = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::closed(vec!["x".to_string()]),
            DimSharding::replicated(),
        ],
    );
    let sh_rep = TensorSharding::replicated("mesh", 2);
    let sh_y_dim1 = TensorSharding::new(
        "mesh",
        vec![
            DimSharding::replicated(),
            DimSharding::closed(vec!["y".to_string()]),
        ],
    );

    let x = b.add_input(ty.clone(), Some(sh_x_rep));
    let gathered = b.add_op(
        OpKind::SdyAllGather {
            input: x,
            gather_dim: 0,
            axes: vec!["x".to_string()],
        },
        ty.clone(),
        Some(sh_rep),
    );
    let scattered = b.add_op(
        OpKind::SdyReduceScatter {
            input: gathered,
            scatter_dim: 1,
            axes: vec!["y".to_string()],
            kind: ReduceKind::Add,
        },
        ty,
        Some(sh_y_dim1),
    );
    let module = b.finish(vec![scattered]);

    verify_module(&module).unwrap();
    let mlir1 = emit_mlir(&module);
    assert!(mlir1.contains("sdy.all_gather"));
    assert!(mlir1.contains("sdy.reduce_scatter"));
    assert_eq!(emit_mlir(&parse_mlir(&mlir1).unwrap()), mlir1);

    let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    let ins = [TensorValue::from_f32(vec![4, 4], vals).unwrap()];
    let ref_out = eval_reference(&module, &ins).unwrap();
    let spmd_out = eval_spmd(&module, &ins).unwrap();
    assert!(!spmd_out.has_unreduced_output);
    assert!(!spmd_out.has_replica_divergence);
    compare_outputs(&ref_out, &spmd_out.global_outputs, 0, true).unwrap();
    for dev in &spmd_out.device_outputs {
        assert_eq!(dev[0].ty.dims(), &[4, 2]);
    }
}

#[test]
fn parse_mlir_rejects_oversized_splat_constants_without_oom_panic() {
    let huge = "module @huge_splat {\n  func.func @main() -> tensor<1073741824x1073741824xf32> {\n    %v0 = stablehlo.constant dense<1.0> : tensor<1073741824x1073741824xf32>\n    return %v0 : tensor<1073741824x1073741824xf32>\n  }\n}";
    assert!(matches!(
        parse_mlir(huge),
        Err(IrError::MlirParseError { .. } | IrError::Core(_))
    ));

    let just_over_limit = "module @over_64mib {\n  func.func @main() -> tensor<16777217xf32> {\n    %v0 = stablehlo.constant dense<1.0> : tensor<16777217xf32>\n    return %v0 : tensor<16777217xf32>\n  }\n}";
    assert!(matches!(
        parse_mlir(just_over_limit),
        Err(IrError::MlirParseError { .. } | IrError::Core(_))
    ));
}

#[test]
fn bounded_differential_seeds() {
    for seed in [0, 1, 42, u64::MAX] {
        let report = run_differential_fuzz(&FuzzConfig {
            iterations: 64,
            seed,
        })
        .unwrap();
        assert_eq!(report.iterations_completed, 64);
        assert_eq!(report.mlir_roundtrips_verified, 128);
        assert_eq!(report.passes_verified, 64);
        assert_eq!(report.spmd_executions_verified, 64);
        assert!(report.mutation_sharpness.fast_math_caught);
        assert!(report.mutation_sharpness.omitted_all_reduce_caught);
    }
}

#[test]
fn shardy_rejects_degenerate_meshes() {
    assert!(matches!(
        ShardyPropagationAndCollectivePass::with_iteration_limit(0),
        Err(IrError::ZeroShardingIterations)
    ));
    let mut b = ModuleBuilder::new("invalid_mesh");
    let x = b.add_input(TensorType::scalar(DType::F32), None);
    b.add_mesh(SdyMesh::new("mesh", vec![]));
    let mut module = b.finish(vec![x]);
    let pass = ShardyPropagationAndCollectivePass::new();
    assert!(matches!(pass.run(&module), Err(IrError::EmptyMesh(_))));
    module.meshes[0].axes.push(MeshAxis::new("x", 0));
    let meshes = std::collections::BTreeMap::from([("mesh", &module.meshes[0])]);
    let sharding = TensorSharding::new("mesh", vec![DimSharding::closed(vec!["x".into()])]);
    assert!(matches!(
        xlaxiom_ir::verify_tensor_sharding(&sharding, &Shape::new(vec![4]).unwrap(), &meshes),
        Err(IrError::InvalidMeshAxisSize { size: 0, .. })
    ));
    assert!(matches!(
        pass.run(&module),
        Err(IrError::InvalidMeshAxisSize { size: 0, .. })
    ));
}

#[test]
fn versioned_text_and_reducer_ssa() {
    let mut b = ModuleBuilder::new("profile");
    let x = b.add_input(TensorType::from_dims(vec![2], DType::F32).unwrap(), None);
    let sum = b.add_op(
        OpKind::Reduce {
            input: x,
            dimensions: vec![0],
            kind: ReduceKind::Add,
        },
        TensorType::scalar(DType::F32),
        None,
    );
    let canonical = emit_mlir(&b.finish(vec![sum]));
    let tagged = canonical.replacen(
        " {",
        " attributes {xlaxiom.stablehlo_version = \"1.0.0\"} {",
        1,
    );
    assert_eq!(emit_mlir(&parse_mlir(&tagged).unwrap()), canonical);
    for version in ["0.9.0", "1.0.1", "2.0.0", "1.0", ""] {
        assert!(matches!(parse_mlir(&tagged.replace("1.0.0",version)),
            Err(IrError::UnsupportedStablehloVersion(v)) if v == version));
    }
    for bad in [
        canonical.replace("%arg_b", "%arg_a"),
        canonical.replace("%red", "%arg_a"),
        tagged.replace("xlaxiom.stablehlo_version", "unknown"),
    ] {
        assert!(matches!(
            parse_mlir(&bad),
            Err(IrError::MlirParseError { .. })
        ));
    }
}

#[test]
fn shardy_never_lowers_partial_results_or_wraps_ids() {
    let mut b = ModuleBuilder::new("bounded");
    b.add_mesh(SdyMesh::new("mesh", vec![MeshAxis::new("x", 2)]));
    let ty = TensorType::from_dims(vec![4], DType::F32).unwrap();
    let x = b.add_input(
        ty.clone(),
        Some(TensorSharding::new(
            "mesh",
            vec![DimSharding::closed(vec!["x".into()])],
        )),
    );
    let y = b.add_op(OpKind::Negate { input: x }, ty, None);
    let mut module = b.finish(vec![y]);
    let pass = ShardyPropagationAndCollectivePass::with_iteration_limit(1).unwrap();
    assert!(matches!(
        pass.run(&module),
        Err(IrError::ShardingDidNotConverge(1))
    ));
    module.ops[0].result = ValueId(usize::MAX);
    module.outputs[0] = ValueId(usize::MAX);
    assert!(matches!(
        ShardyPropagationAndCollectivePass::new().run(&module),
        Err(IrError::ValueIdOverflow)
    ));
}

#[test]
fn python_multi_output_cache_vector() {
    use xlaxiom_core::{hex_encode, sha256};
    let mut b = ModuleBuilder::new("xlaxiom");
    let ty = TensorType::from_dims(vec![2], DType::F32).unwrap();
    let x = b.add_input(ty.clone(), None);
    let y = b.add_op(OpKind::Negate { input: x }, ty, None);
    let source = emit_mlir(&b.finish(vec![y, x]));
    let contract = r#"{"allow_fast_math":false,"dtype":"f32","max_ulp":0,"preserve_nan":true,"preserve_signed_zero":true,"preserve_subnormals":true}"#;
    assert_eq!(
        hex_encode(&sha256(source.as_bytes())),
        "aa78d2d73d4b45d125aa3a661951f791891e1d1e5355f236193062b0436811a3"
    );
    assert_eq!(
        hex_encode(&sha256(format!("{source}\n{contract}").as_bytes())),
        "8b81c7e37a1098d56142fc2163b31e1e3807543f4c27aa67519a45953bf6f322"
    );
}
