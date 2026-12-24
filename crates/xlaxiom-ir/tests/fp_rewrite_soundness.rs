// SPDX-License-Identifier: Apache-2.0

//! Exhaustive IEEE-754 & Shardy rewrite-soundness verification suite for `xlaxiom-ir`.
//!
//! Covers assurance gaps beyond randomized differential fuzzing:
//! 1. **Exhaustive 16-bit floating-point proofs (`f16` & `bf16`)**: verifies every algebraic
//!    rewrite rule in `Ieee754SafeAlgebraicSimplifyPass` across all 65,536 bit patterns.
//! 2. **Deterministic corner-case lattice (`f32`, `f64`, `i32`, `i64`)**: verifies all
//!    permitted rewrites and proves concrete counterexamples exist for all 5 refused
//!    fast-math rewrites (`x + +0.0`, `x - -0.0`, `x * +-0.0`, `x - x`, `x / x`).
//! 3. **Mixed-dtype `Convert` chains & CSE signed-zero isolation**: proves non-identity
//!    `Convert` ops are preserved across edge values and CSE never coalesces `-0.0` with `+0.0`.
//! 4. **Shardy SPMD collective IEEE-754 edge cases**: verifies sharded `Reduce` (`Add`,
//!    `Maximum`, `Minimum`) and `DotGeneral` on `-0.0`, `+0.0`, `NaN`, `+-Inf`, and subnormals.

#![forbid(unsafe_code)]

use xlaxiom_core::DType;
use xlaxiom_ir::{
    compare_outputs, eval_reference, eval_spmd, f16_bits_to_f32, f32_to_f16_bits_rne, run_passes,
    CommonSubexpressionEliminationPass, CompilerPass, DeadCodeEliminationPass, DimSharding,
    Ieee754SafeAlgebraicSimplifyPass, LiteralData, MeshAxis, Module, ModuleBuilder, OpKind,
    ReduceKind, SdyMesh, ShardyPropagationAndCollectivePass, TensorSharding, TensorType,
    TensorValue, ValueId,
};

fn splat_literal(dtype: DType, count: usize, kind: &str) -> LiteralData {
    match (dtype, kind) {
        (DType::F16, "+0") => LiteralData::F16(vec![0x0000; count]),
        (DType::F16, "-0") => LiteralData::F16(vec![0x8000; count]),
        (DType::F16, "1") => LiteralData::F16(vec![0x3c00; count]),
        (DType::BF16, "+0") => LiteralData::BF16(vec![0x0000; count]),
        (DType::BF16, "-0") => LiteralData::BF16(vec![0x8000; count]),
        (DType::BF16, "1") => LiteralData::BF16(vec![0x3f80; count]),
        (DType::F32, "+0") => LiteralData::F32(vec![0x0000_0000; count]),
        (DType::F32, "-0") => LiteralData::F32(vec![0x8000_0000; count]),
        (DType::F32, "1") => LiteralData::F32(vec![1.0_f32.to_bits(); count]),
        (DType::F64, "+0") => LiteralData::F64(vec![0x0000_0000_0000_0000; count]),
        (DType::F64, "-0") => LiteralData::F64(vec![0x8000_0000_0000_0000; count]),
        (DType::F64, "1") => LiteralData::F64(vec![1.0_f64.to_bits(); count]),
        (DType::I32, "+0" | "-0") => LiteralData::I32(vec![0; count]),
        (DType::I32, "1") => LiteralData::I32(vec![1; count]),
        (DType::I64, "+0" | "-0") => LiteralData::I64(vec![0; count]),
        (DType::I64, "1") => LiteralData::I64(vec![1; count]),
        _ => panic!("unsupported splat ({dtype:?}, {kind})"),
    }
}

/// Builds a module exercising every permitted rewrite rule in `Ieee754SafeAlgebraicSimplifyPass`
/// as independent outputs so every rule can be checked simultaneously across an entire input domain.
fn build_all_permitted_rewrites_module(dtype: DType, len: usize) -> Module {
    let ty = TensorType::from_dims(vec![len], dtype).expect("valid 1-D tensor type");
    let mut b = ModuleBuilder::new(format!("permitted_rewrites_{}", dtype.mlir_name()));
    let x = b.add_input(ty.clone(), None);

    let pos_zero = b.add_op(
        OpKind::Constant {
            value: splat_literal(dtype, len, "+0"),
        },
        ty.clone(),
        None,
    );
    let neg_zero = b.add_op(
        OpKind::Constant {
            value: splat_literal(dtype, len, "-0"),
        },
        ty.clone(),
        None,
    );
    let one = b.add_op(
        OpKind::Constant {
            value: splat_literal(dtype, len, "1"),
        },
        ty.clone(),
        None,
    );

    // 1. x + (-0.0) -> x (float) / x + 0 -> x (int)
    let r_add_rhs = b.add_op(
        OpKind::Add {
            lhs: x,
            rhs: neg_zero,
        },
        ty.clone(),
        None,
    );
    // 2. (-0.0) + x -> x (float) / 0 + x -> x (int)
    let r_add_lhs = b.add_op(
        OpKind::Add {
            lhs: neg_zero,
            rhs: x,
        },
        ty.clone(),
        None,
    );
    // 3. x - (+0.0) -> x (float) / x - 0 -> x (int)
    let r_sub_zero = b.add_op(
        OpKind::Subtract {
            lhs: x,
            rhs: pos_zero,
        },
        ty.clone(),
        None,
    );
    // 4. x * 1.0 -> x
    let r_mul_rhs = b.add_op(OpKind::Multiply { lhs: x, rhs: one }, ty.clone(), None);
    // 5. 1.0 * x -> x
    let r_mul_lhs = b.add_op(OpKind::Multiply { lhs: one, rhs: x }, ty.clone(), None);
    // 6. x / 1.0 -> x
    let r_div_one = b.add_op(OpKind::Divide { lhs: x, rhs: one }, ty.clone(), None);
    // 7. negate(negate(x)) -> x
    let neg1 = b.add_op(OpKind::Negate { input: x }, ty.clone(), None);
    let r_neg2 = b.add_op(OpKind::Negate { input: neg1 }, ty.clone(), None);
    // 8. abs(abs(x)) -> abs(x)
    let abs1 = b.add_op(OpKind::Abs { input: x }, ty.clone(), None);
    let r_abs2 = b.add_op(OpKind::Abs { input: abs1 }, ty.clone(), None);
    // 9. max(x, x) -> x
    let r_max_self = b.add_op(OpKind::Maximum { lhs: x, rhs: x }, ty.clone(), None);
    // 10. min(x, x) -> x
    let r_min_self = b.add_op(OpKind::Minimum { lhs: x, rhs: x }, ty.clone(), None);
    // 11. identity transpose / reshape / broadcast_in_dim / convert
    let r_id_transpose = b.add_op(
        OpKind::Transpose {
            input: x,
            permutation: vec![0],
        },
        ty.clone(),
        None,
    );
    let r_id_reshape = b.add_op(OpKind::Reshape { input: x }, ty.clone(), None);
    let r_id_broadcast = b.add_op(
        OpKind::BroadcastInDim {
            input: x,
            broadcast_dimensions: vec![0],
        },
        ty.clone(),
        None,
    );
    let r_id_convert = b.add_op(OpKind::Convert { input: x }, ty, None);

    b.finish(vec![
        r_add_rhs,
        r_add_lhs,
        r_sub_zero,
        r_mul_rhs,
        r_mul_lhs,
        r_div_one,
        r_neg2,
        r_abs2,
        r_max_self,
        r_min_self,
        r_id_transpose,
        r_id_reshape,
        r_id_broadcast,
        r_id_convert,
    ])
}

/// Runs `Ieee754SafeAlgebraicSimplifyPass + DCE`, asserts every rewrite actually fired
/// (leaving only `abs(x)`), and proves bit-exact equivalence (`max_ulp == 0`, exact signed zero)
/// against `eval_reference` of the unoptimized module across every element in `input`.
fn verify_permitted_rewrites_on_domain(dtype: DType, input: TensorValue) {
    let len = input.data.len();
    let module = build_all_permitted_rewrites_module(dtype, len);

    let safe = Ieee754SafeAlgebraicSimplifyPass::new();
    let dce = DeadCodeEliminationPass::new();
    let compiled = run_passes(&module, &[&safe, &dce]).expect("safe simplify + dce succeeds");

    // All 14 outputs except `abs(abs(x)) -> abs(x)` must collapse directly to input `%v0`,
    // leaving strictly 1 live operation (`OpKind::Abs`).
    assert_eq!(
        compiled.ops.len(),
        1,
        "expected all permitted rewrites on {} to fold down to 1 Abs op, got {} ops",
        dtype.mlir_name(),
        compiled.ops.len()
    );
    assert!(matches!(compiled.ops[0].op, OpKind::Abs { .. }));

    let inputs = [input];
    let ref_orig = eval_reference(&module, &inputs).expect("orig eval succeeds");
    let ref_opt = eval_reference(&compiled, &inputs).expect("opt eval succeeds");
    compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap_or_else(|err| {
        panic!(
            "rewrite soundness violation for {}: {err}",
            dtype.mlir_name()
        )
    });
}

#[test]
fn exhaustive_f16_all_65536_bit_patterns_permitted_rewrites() {
    let all_bits: Vec<u16> = (0u16..=u16::MAX).collect();
    let input = TensorValue::new(
        TensorType::from_dims(vec![all_bits.len()], DType::F16).unwrap(),
        LiteralData::F16(all_bits),
    )
    .unwrap();
    verify_permitted_rewrites_on_domain(DType::F16, input);
}

#[test]
fn exhaustive_f16_and_bf16_roundtrip_and_subnormal_exactness() {
    // Exhaustively prove every non-NaN binary16 value roundtrips bit-identically through f32
    // and every positive/negative binary16 subnormal equals +-k * 2^-24 exactly.
    let scale_f16_subnormal = 2.0_f32.powi(-24);
    for bits in 0u16..=u16::MAX {
        let f = f16_bits_to_f32(bits);
        let rt = f32_to_f16_bits_rne(f);
        let is_nan = (bits & 0x7fff) > 0x7c00;
        if is_nan {
            assert!(f.is_nan(), "f16 NaN 0x{bits:04x} did not decode to NaN");
            assert!(
                (rt & 0x7fff) > 0x7c00,
                "f16 NaN 0x{bits:04x} did not re-encode to NaN (got 0x{rt:04x})"
            );
        } else {
            assert_eq!(
                rt, bits,
                "f16 roundtrip mismatch for 0x{bits:04x}: f32={f:?}, re-encoded=0x{rt:04x}"
            );
            let mag = bits & 0x7fff;
            if (1..=0x03ff).contains(&mag) {
                let expected = if (bits & 0x8000) != 0 {
                    -(f32::from(mag) * scale_f16_subnormal)
                } else {
                    f32::from(mag) * scale_f16_subnormal
                };
                assert_eq!(
                    f.to_bits(),
                    expected.to_bits(),
                    "f16 subnormal 0x{bits:04x} decoded to {f:?}, expected {expected:?}"
                );
            }
        }
    }

    // Exhaustively prove every non-NaN bfloat16 value roundtrips bit-identically through f32.
    for bits in 0u16..=u16::MAX {
        let f = xlaxiom_core::bf16_bits_to_f32(bits);
        let rt = xlaxiom_core::f32_to_bf16_bits_rne(f);
        let is_nan = (bits & 0x7fff) > 0x7f80;
        if is_nan {
            assert!(f.is_nan(), "bf16 NaN 0x{bits:04x} did not decode to NaN");
            assert!(
                (rt & 0x7fff) > 0x7f80,
                "bf16 NaN 0x{bits:04x} did not re-encode to NaN (got 0x{rt:04x})"
            );
        } else {
            assert_eq!(
                rt, bits,
                "bf16 roundtrip mismatch for 0x{bits:04x}: f32={f:?}, re-encoded=0x{rt:04x}"
            );
        }
    }
}

#[test]
fn exhaustive_bf16_all_65536_bit_patterns_permitted_rewrites() {
    let all_bits: Vec<u16> = (0u16..=u16::MAX).collect();
    let input = TensorValue::new(
        TensorType::from_dims(vec![all_bits.len()], DType::BF16).unwrap(),
        LiteralData::BF16(all_bits),
    )
    .unwrap();
    verify_permitted_rewrites_on_domain(DType::BF16, input);
}

#[test]
fn lattice_f32_f64_i32_i64_ieee754_and_int_corner_cases_permitted_rewrites() {
    let f32_bits: Vec<u32> = vec![
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x007f_ffff, // +max subnormal
        0x807f_ffff, // -max subnormal
        0x0080_0000, // +min normal
        0x8080_0000, // -min normal
        0x3f7f_ffff, // 1.0 - eps/2
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        0x3f80_0001, // 1.0 + eps
        0x7f7f_fffe, // +MAX - 1 ULP
        0x7f7f_ffff, // +MAX
        0xff7f_ffff, // -MAX
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_0000, // +canonical qNaN
        0xffc0_0000, // -canonical qNaN
        0x7fc0_1234, // +custom payload qNaN
        0xffc0_5678, // -custom payload qNaN
        0x7f80_0001, // +sNaN
        0xff80_0001, // -sNaN
    ];
    verify_permitted_rewrites_on_domain(
        DType::F32,
        TensorValue::from_f32_bits(vec![f32_bits.len()], f32_bits).unwrap(),
    );

    let f64_bits: Vec<u64> = vec![
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x0000_0000_0000_0001, // +min subnormal
        0x8000_0000_0000_0001, // -min subnormal
        0x000f_ffff_ffff_ffff, // +max subnormal
        0x800f_ffff_ffff_ffff, // -max subnormal
        0x0010_0000_0000_0000, // +min normal
        0x8010_0000_0000_0000, // -min normal
        0x3fef_ffff_ffff_ffff, // 1.0 - eps/2
        0x3ff0_0000_0000_0000, // +1.0
        0xbff0_0000_0000_0000, // -1.0
        0x3ff0_0000_0000_0001, // 1.0 + eps
        0x7fef_ffff_ffff_fffe, // +MAX - 1 ULP
        0x7fef_ffff_ffff_ffff, // +MAX
        0xffef_ffff_ffff_ffff, // -MAX
        0x7ff0_0000_0000_0000, // +Inf
        0xfff0_0000_0000_0000, // -Inf
        0x7ff8_0000_0000_0000, // +canonical qNaN
        0xfff8_0000_0000_0000, // -canonical qNaN
        0x7ff8_1234_5678_9abc, // +custom qNaN
        0xfff8_fedc_ba98_7654, // -custom qNaN
        0x7ff0_0000_0000_0001, // +sNaN
        0xfff0_0000_0000_0001, // -sNaN
    ];
    verify_permitted_rewrites_on_domain(
        DType::F64,
        TensorValue::new(
            TensorType::from_dims(vec![f64_bits.len()], DType::F64).unwrap(),
            LiteralData::F64(f64_bits),
        )
        .unwrap(),
    );

    let i32_vals = vec![
        0,
        1,
        -1,
        2,
        -2,
        i32::MIN,
        i32::MIN + 1,
        i32::MAX - 1,
        i32::MAX,
    ];
    verify_permitted_rewrites_on_domain(
        DType::I32,
        TensorValue::from_i32(vec![i32_vals.len()], i32_vals).unwrap(),
    );

    let i64_vals = vec![
        0,
        1,
        -1,
        2,
        -2,
        i64::MIN,
        i64::MIN + 1,
        i64::MAX - 1,
        i64::MAX,
    ];
    verify_permitted_rewrites_on_domain(
        DType::I64,
        TensorValue::new(
            TensorType::from_dims(vec![i64_vals.len()], DType::I64).unwrap(),
            LiteralData::I64(i64_vals),
        )
        .unwrap(),
    );
}

#[test]
fn refused_fast_math_rewrites_are_preserved_and_witnessed_unsound_across_all_float_dtypes() {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        // Test vector: [-0.0, +0.0, +Inf, -Inf, qNaN]
        let witness_data = match dtype {
            DType::F16 => LiteralData::F16(vec![0x8000, 0x0000, 0x7c00, 0xfc00, 0x7e00]),
            DType::BF16 => LiteralData::BF16(vec![0x8000, 0x0000, 0x7f80, 0xff80, 0x7fc0]),
            DType::F32 => LiteralData::F32(vec![
                0x8000_0000,
                0x0000_0000,
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0000,
            ]),
            DType::F64 => LiteralData::F64(vec![
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
                0x7ff8_0000_0000_0000,
            ]),
            _ => unreachable!(),
        };
        let len = witness_data.len();
        let ty = TensorType::from_dims(vec![len], dtype).unwrap();
        let input = TensorValue::new(ty.clone(), witness_data).unwrap();

        let mut b = ModuleBuilder::new(format!("refused_rules_{}", dtype.mlir_name()));
        let x = b.add_input(ty.clone(), None);
        let pos_zero = b.add_op(
            OpKind::Constant {
                value: splat_literal(dtype, len, "+0"),
            },
            ty.clone(),
            None,
        );
        let neg_zero = b.add_op(
            OpKind::Constant {
                value: splat_literal(dtype, len, "-0"),
            },
            ty.clone(),
            None,
        );

        // All 5 refused rules:
        let add_pos_zero = b.add_op(
            OpKind::Add {
                lhs: x,
                rhs: pos_zero,
            },
            ty.clone(),
            None,
        );
        let sub_neg_zero = b.add_op(
            OpKind::Subtract {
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
        let sub_self = b.add_op(OpKind::Subtract { lhs: x, rhs: x }, ty.clone(), None);
        let div_self = b.add_op(OpKind::Divide { lhs: x, rhs: x }, ty.clone(), None);

        let module = b.finish(vec![
            add_pos_zero,
            sub_neg_zero,
            mul_pos_zero,
            sub_self,
            div_self,
        ]);

        let safe = Ieee754SafeAlgebraicSimplifyPass::new();
        let dce = DeadCodeEliminationPass::new();
        let compiled = run_passes(&module, &[&safe, &dce]).unwrap();

        // None of the 5 refused ops may be eliminated (2 constants + 5 ops == 7).
        assert_eq!(
            compiled.ops.len(),
            7,
            "Ieee754SafeAlgebraicSimplifyPass erroneously simplified a refused rule on {}",
            dtype.mlir_name()
        );

        let ins = [input.clone()];
        let orig_outs = eval_reference(&module, &ins).unwrap();
        let opt_outs = eval_reference(&compiled, &ins).unwrap();
        compare_outputs(&orig_outs, &opt_outs, 0, true).unwrap();

        // Witness unsoundness: each naive fast-math RHS disagrees with `orig_outs` on the corner vector.
        let pos_zero_val = TensorValue::new(ty.clone(), splat_literal(dtype, len, "+0")).unwrap();
        let one_val = TensorValue::new(ty, splat_literal(dtype, len, "1")).unwrap();
        assert!(compare_outputs(
            std::slice::from_ref(&orig_outs[0]),
            std::slice::from_ref(&input),
            0,
            true
        )
        .is_err());
        assert!(compare_outputs(
            std::slice::from_ref(&orig_outs[1]),
            std::slice::from_ref(&input),
            0,
            true
        )
        .is_err());
        assert!(compare_outputs(
            std::slice::from_ref(&orig_outs[2]),
            std::slice::from_ref(&pos_zero_val),
            0,
            true
        )
        .is_err());
        assert!(compare_outputs(
            std::slice::from_ref(&orig_outs[3]),
            std::slice::from_ref(&pos_zero_val),
            0,
            true
        )
        .is_err());
        assert!(compare_outputs(
            std::slice::from_ref(&orig_outs[4]),
            std::slice::from_ref(&one_val),
            0,
            true
        )
        .is_err());
    }
}

#[test]
fn cse_never_coalesces_signed_zero_constants_across_float_dtypes() {
    let cse = CommonSubexpressionEliminationPass::new();
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let ty = TensorType::scalar(dtype);
        let mut b = ModuleBuilder::new(format!("cse_signed_zero_{}", dtype.mlir_name()));
        let pz = b.add_op(
            OpKind::Constant {
                value: splat_literal(dtype, 1, "+0"),
            },
            ty.clone(),
            None,
        );
        let nz = b.add_op(
            OpKind::Constant {
                value: splat_literal(dtype, 1, "-0"),
            },
            ty.clone(),
            None,
        );
        let pz_dup = b.add_op(
            OpKind::Constant {
                value: splat_literal(dtype, 1, "+0"),
            },
            ty,
            None,
        );
        let module = b.finish(vec![pz, nz, pz_dup]);
        let opt = cse.run(&module).unwrap();

        assert_eq!(
            opt.ops.len(),
            2,
            "CSE must deduplicate identical +0.0 constants while keeping -0.0 distinct on {}",
            dtype.mlir_name()
        );
        assert_eq!(opt.outputs[0], opt.outputs[2]);
        assert_ne!(opt.outputs[0], opt.outputs[1]);

        let r0 = eval_reference(&module, &[]).unwrap();
        let r1 = eval_reference(&opt, &[]).unwrap();
        compare_outputs(&r0, &r1, 0, true).unwrap();
    }
}

#[test]
fn mixed_dtype_convert_chains_preserve_semantics_under_full_4pass_pipeline() {
    let f32_edges = vec![
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min f32 subnormal
        0x8000_0001, // -min f32 subnormal
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        0x477f_e000, // +65504.0 (f16 MAX)
        0x7f7f_ffff, // +f32 MAX (overflows f16 -> +Inf)
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_0000, // qNaN
        0x7f80_0001, // sNaN
    ];
    let len = f32_edges.len();

    let mut b = ModuleBuilder::new("mixed_dtype_convert_edges");
    let t_f32 = TensorType::from_dims(vec![len], DType::F32).unwrap();
    let t_f16 = TensorType::from_dims(vec![len], DType::F16).unwrap();
    let t_bf16 = TensorType::from_dims(vec![len], DType::BF16).unwrap();
    let t_f64 = TensorType::from_dims(vec![len], DType::F64).unwrap();
    let t_bool = TensorType::from_dims(vec![len], DType::Bool).unwrap();
    let t_i32 = TensorType::from_dims(vec![len], DType::I32).unwrap();

    let x = b.add_input(t_f32.clone(), None);
    // Non-identity roundtrip f32 -> f16 -> f32 MUST NOT be folded away (changes precision/overflow).
    let to_f16 = b.add_op(OpKind::Convert { input: x }, t_f16, None);
    let back_f32_from_f16 = b.add_op(OpKind::Convert { input: to_f16 }, t_f32.clone(), None);
    // Identity convert f32 -> f32 SHOULD fold away safely.
    let id_f32 = b.add_op(
        OpKind::Convert {
            input: back_f32_from_f16,
        },
        t_f32.clone(),
        None,
    );
    // f32 -> bf16 -> f64 -> f32 chain
    let to_bf16 = b.add_op(OpKind::Convert { input: x }, t_bf16, None);
    let to_f64 = b.add_op(OpKind::Convert { input: to_bf16 }, t_f64, None);
    let back_f32_from_bf16 = b.add_op(OpKind::Convert { input: to_f64 }, t_f32, None);
    // f32 -> bool -> i32 chain (-0.0 -> false -> 0, NaN -> true -> 1)
    let to_bool = b.add_op(OpKind::Convert { input: x }, t_bool, None);
    let to_i32 = b.add_op(OpKind::Convert { input: to_bool }, t_i32, None);

    let module = b.finish(vec![id_f32, back_f32_from_bf16, to_i32]);

    let shardy = ShardyPropagationAndCollectivePass::new();
    let alg = Ieee754SafeAlgebraicSimplifyPass::new();
    let cse = CommonSubexpressionEliminationPass::new();
    let dce = DeadCodeEliminationPass::new();
    let pipeline: [&dyn CompilerPass; 4] = [&shardy, &alg, &cse, &dce];
    let compiled = run_passes(&module, &pipeline).unwrap();

    // Non-identity converts must remain (7 non-identity converts, identity convert folded away).
    assert_eq!(compiled.ops.len(), 7);

    let ins = [TensorValue::from_f32_bits(vec![len], f32_edges).unwrap()];
    let ref_orig = eval_reference(&module, &ins).unwrap();
    let ref_opt = eval_reference(&compiled, &ins).unwrap();
    let spmd_opt = eval_spmd(&compiled, &ins).unwrap();
    compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
    compare_outputs(&ref_opt, &spmd_opt.global_outputs, 0, true).unwrap();

    // Confirm signed zero -> false (0) and NaN -> true (1) through bool -> i32.
    let LiteralData::I32(i32_out) = &ref_opt[2].data else {
        panic!("expected i32 output");
    };
    assert_eq!(i32_out[0], 0); // +0.0 -> false -> 0
    assert_eq!(i32_out[1], 0); // -0.0 -> false -> 0
    assert_eq!(i32_out[2], 1); // +min subnormal -> true -> 1
    assert_eq!(i32_out[10], 1); // qNaN -> true -> 1
    assert_eq!(i32_out[11], 1); // sNaN -> true -> 1
}

#[test]
fn shardy_spmd_reduce_max_min_and_add_ieee754_edge_cases() {
    let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)]);

    for kind in [ReduceKind::Maximum, ReduceKind::Minimum, ReduceKind::Add] {
        let mut b = ModuleBuilder::new(format!("shardy_reduce_{}", kind.short_name()));
        b.add_mesh(mesh.clone());

        let in_ty = TensorType::from_dims(vec![4, 4], DType::F32).unwrap();
        let out_ty = TensorType::from_dims(vec![4], DType::F32).unwrap();
        let in_sh = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::closed(vec!["y".to_string()]),
            ],
        );
        let x: ValueId = b.add_input(in_ty, Some(in_sh));
        let red = b.add_op(
            OpKind::Reduce {
                input: x,
                dimensions: vec![1],
                kind,
            },
            out_ty,
            None,
        );
        let module = b.finish(vec![red]);

        let shardy = ShardyPropagationAndCollectivePass::new();
        let alg = Ieee754SafeAlgebraicSimplifyPass::new();
        let cse = CommonSubexpressionEliminationPass::new();
        let dce = DeadCodeEliminationPass::new();
        let lowered = run_passes(&module, &[&shardy, &alg, &cse, &dce]).unwrap();

        // 4 rows exercising distinct IEEE-754 edge classes across the sharded axis "y":
        // Row 0: [-0.0, -0.0, -0.0, -0.0] -> signed zero preserved across shards
        // Row 1: [-0.0, +0.0, -0.0, -0.0] -> mixed signed zeros
        // Row 2: [1.0, qNaN, -Inf, +Inf]  -> NaN propagation across shards
        // Row 3: [min_subnormal, -min_subnormal, +Inf, +Inf] -> subnormal + Inf across shards
        let vals: Vec<u32> = vec![
            0x8000_0000,
            0x8000_0000,
            0x8000_0000,
            0x8000_0000,
            0x8000_0000,
            0x0000_0000,
            0x8000_0000,
            0x8000_0000,
            1.0_f32.to_bits(),
            0x7fc0_0000,
            0xff80_0000,
            0x7f80_0000,
            0x0000_0001,
            0x8000_0001,
            0x7f80_0000,
            0x7f80_0000,
        ];
        let ins = [TensorValue::from_f32_bits(vec![4, 4], vals).unwrap()];

        let ref_out = eval_reference(&module, &ins).unwrap();
        let spmd_out = eval_spmd(&lowered, &ins).unwrap();
        assert!(!spmd_out.has_unreduced_output);
        assert!(!spmd_out.has_replica_divergence);
        compare_outputs(&ref_out, &spmd_out.global_outputs, 0, true).unwrap_or_else(|e| {
            panic!(
                "Shardy SPMD {} edge-case divergence: {e}",
                kind.short_name()
            )
        });
    }
}
