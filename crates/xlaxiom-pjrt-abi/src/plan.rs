// SPDX-License-Identifier: Apache-2.0

//! Compilation pipeline wrapper (`xlaxiom-ir` + `xlaxiom-receipt`) and zero-heap slot execution plan.

use std::collections::BTreeMap;

use xlaxiom_core::{bf16_bits_to_f32, f32_to_bf16_bits_rne, sha256, DType};
use xlaxiom_ir::{
    emit_mlir, f16_bits_to_f32, f32_to_f16_bits_rne, parse_mlir, verify_module,
    CommonSubexpressionEliminationPass, CompilerPass, DeadCodeEliminationPass,
    Ieee754SafeAlgebraicSimplifyPass, IrError, LiteralData, Module, OpKind, ReduceKind,
    ShardyPropagationAndCollectivePass,
};
use xlaxiom_receipt::{CompilationReceipt, PassRecord, PrecisionContract};

use crate::abi::{PJRT_Error_Code, PJRT_MAX_RANK};

/// Pre-compiled executable state holding the lowered module, sealed compilation receipt,
/// and a zero-heap flat slot execution plan.
#[derive(Debug)]
pub(crate) struct ExecutablePayload {
    pub(crate) receipt_sha256: [u8; 32],
    pub(crate) plan: CompiledPlan,
}

#[derive(Debug, Clone)]
pub(crate) struct SlotSpec {
    pub(crate) dtype: DType,
    pub(crate) rank: usize,
    pub(crate) dims: [usize; PJRT_MAX_RANK],
    pub(crate) byte_len: usize,
    pub(crate) align: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum UnaryOpKind {
    Abs,
    Negate,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum BinaryOpKind {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
}

#[derive(Debug, Clone)]
pub(crate) struct DotGeneralSpec {
    pub(crate) lhs: usize,
    pub(crate) rhs: usize,
    pub(crate) l_dims: [usize; PJRT_MAX_RANK],
    pub(crate) l_rank: usize,
    pub(crate) r_dims: [usize; PJRT_MAX_RANK],
    pub(crate) r_rank: usize,
    pub(crate) out_dims: [usize; PJRT_MAX_RANK],
    pub(crate) out_rank: usize,
    pub(crate) batch_l: [usize; PJRT_MAX_RANK],
    pub(crate) batch_r: [usize; PJRT_MAX_RANK],
    pub(crate) batch_count: usize,
    pub(crate) non_l: [usize; PJRT_MAX_RANK],
    pub(crate) non_l_count: usize,
    pub(crate) non_r: [usize; PJRT_MAX_RANK],
    pub(crate) non_r_count: usize,
    pub(crate) contract_l: [usize; PJRT_MAX_RANK],
    pub(crate) contract_r: [usize; PJRT_MAX_RANK],
    pub(crate) contract_count: usize,
    pub(crate) dtype: DType,
}

#[derive(Debug, Clone)]
pub(crate) enum PlanOpKind {
    Constant {
        bytes: Vec<u8>,
    },
    Unary {
        kind: UnaryOpKind,
        input: usize,
        dtype: DType,
        len: usize,
    },
    Convert {
        input: usize,
        src_dtype: DType,
        dst_dtype: DType,
        len: usize,
    },
    Binary {
        kind: BinaryOpKind,
        lhs: usize,
        rhs: usize,
        dtype: DType,
        len: usize,
    },
    Copy {
        input: usize,
    },
    FoldCollective {
        input: usize,
        extra_factor: usize,
        kind: ReduceKind,
        dtype: DType,
        len: usize,
    },
    BroadcastInDim {
        input: usize,
        in_dims: [usize; PJRT_MAX_RANK],
        in_rank: usize,
        out_dims: [usize; PJRT_MAX_RANK],
        out_rank: usize,
        broadcast_dims: [usize; PJRT_MAX_RANK],
        dtype: DType,
    },
    Transpose {
        input: usize,
        in_dims: [usize; PJRT_MAX_RANK],
        in_rank: usize,
        out_dims: [usize; PJRT_MAX_RANK],
        out_rank: usize,
        permutation: [usize; PJRT_MAX_RANK],
        dtype: DType,
    },
    Reduce {
        input: usize,
        in_dims: [usize; PJRT_MAX_RANK],
        in_rank: usize,
        out_dims: [usize; PJRT_MAX_RANK],
        out_rank: usize,
        reduced_dims: [usize; PJRT_MAX_RANK],
        reduced_count: usize,
        surviving_dims: [usize; PJRT_MAX_RANK],
        surviving_count: usize,
        kind: ReduceKind,
        dtype: DType,
    },
    DotGeneral(Box<DotGeneralSpec>),
}

#[derive(Debug, Clone)]
pub(crate) struct PlanOp {
    pub(crate) out_slot: usize,
    pub(crate) kind: PlanOpKind,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledPlan {
    pub(crate) num_inputs: usize,
    pub(crate) slots: Vec<SlotSpec>,
    pub(crate) ops: Vec<PlanOp>,
    pub(crate) output_slots: Vec<usize>,
}

fn pack_dims(dims: &[usize]) -> Result<(usize, [usize; PJRT_MAX_RANK]), PJRT_Error_Code> {
    if dims.len() > PJRT_MAX_RANK {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let mut out = [0usize; PJRT_MAX_RANK];
    out[..dims.len()].copy_from_slice(dims);
    Ok((dims.len(), out))
}

fn literal_to_ne_bytes(lit: &LiteralData) -> Vec<u8> {
    match lit {
        LiteralData::F16(v) | LiteralData::BF16(v) => {
            let mut bytes = Vec::with_capacity(v.len() * 2);
            for &b in v {
                bytes.extend_from_slice(&b.to_ne_bytes());
            }
            bytes
        }
        LiteralData::F32(v) => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &b in v {
                bytes.extend_from_slice(&b.to_ne_bytes());
            }
            bytes
        }
        LiteralData::F64(v) => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &b in v {
                bytes.extend_from_slice(&b.to_ne_bytes());
            }
            bytes
        }
        LiteralData::I32(v) => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &b in v {
                bytes.extend_from_slice(&b.to_ne_bytes());
            }
            bytes
        }
        LiteralData::I64(v) => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &b in v {
                bytes.extend_from_slice(&b.to_ne_bytes());
            }
            bytes
        }
        LiteralData::Bool(v) => v.clone(),
    }
}

fn mesh_commitment(module: &Module) -> [u8; 32] {
    let mut canonical = String::new();
    for mesh in &module.meshes {
        canonical.push_str(&mesh.name);
        canonical.push(':');
        for ax in &mesh.axes {
            canonical.push_str(&ax.name);
            canonical.push('=');
            canonical.push_str(&ax.size.to_string());
            canonical.push(';');
        }
        canonical.push('\n');
    }
    sha256(canonical.as_bytes())
}

/// Exhaustively maps every [`IrError`] variant to a stable [`PJRT_Error_Code`].
///
/// Intentionally avoids a wildcard `_` arm so adding a new `IrError` variant in `xlaxiom-ir`
/// forces an explicit ABI mapping review here at compile time.
pub(crate) fn map_ir_error_to_pjrt(err: &IrError) -> PJRT_Error_Code {
    match err {
        IrError::UnsupportedStablehloVersion(_) => PJRT_Error_Code::Unimplemented,
        IrError::MeshOverflow(_)
        | IrError::ValueIdOverflow
        | IrError::ShardingDidNotConverge(_) => PJRT_Error_Code::ResourceExhausted,
        IrError::PassError { .. } | IrError::InterpError(_) | IrError::FuzzFailure(_) => {
            PJRT_Error_Code::Internal
        }
        IrError::Core(_)
        | IrError::InvalidIdentifier { .. }
        | IrError::DuplicateValueId(_)
        | IrError::UndefinedValueId(_)
        | IrError::NonDominatedUse { .. }
        | IrError::DuplicateMeshName(_)
        | IrError::UnknownMesh(_)
        | IrError::DuplicateMeshAxis { .. }
        | IrError::UnknownMeshAxis { .. }
        | IrError::InvalidMeshAxisSize { .. }
        | IrError::EmptyMesh(_)
        | IrError::ZeroShardingIterations
        | IrError::EmptyOutputs
        | IrError::DuplicateAxisInSharding { .. }
        | IrError::ShardingRankMismatch { .. }
        | IrError::DimensionNotDivisible { .. }
        | IrError::TypeMismatch { .. }
        | IrError::UnsupportedDType { .. }
        | IrError::InvalidTranspose { .. }
        | IrError::InvalidDotGeneral { .. }
        | IrError::InvalidReshape { .. }
        | IrError::InvalidBroadcast { .. }
        | IrError::InvalidReduction { .. }
        | IrError::InvalidShardyOp { .. }
        | IrError::LiteralCountMismatch { .. }
        | IrError::LiteralDTypeMismatch { .. }
        | IrError::InvalidBoolLiteral(_)
        | IrError::MlirParseError { .. }
        | IrError::DivisionByZero => PJRT_Error_Code::InvalidArgument,
    }
}

pub(crate) fn compile_mlir_and_seal(mlir_text: &str) -> Result<ExecutablePayload, PJRT_Error_Code> {
    let source_mod = parse_mlir(mlir_text).map_err(|err| map_ir_error_to_pjrt(&err))?;
    verify_module(&source_mod).map_err(|err| map_ir_error_to_pjrt(&err))?;

    let source_ir_sha256 = sha256(emit_mlir(&source_mod).as_bytes());
    let mesh_sha256 = mesh_commitment(&source_mod);

    let shardy_pass = ShardyPropagationAndCollectivePass::new();
    let alg_pass = Ieee754SafeAlgebraicSimplifyPass::new();
    let cse_pass = CommonSubexpressionEliminationPass::new();
    let dce_pass = DeadCodeEliminationPass::new();
    let passes: [&dyn CompilerPass; 4] = [&shardy_pass, &alg_pass, &cse_pass, &dce_pass];

    let mut current = source_mod;
    let mut pass_records = Vec::with_capacity(passes.len());
    for pass in passes {
        current = pass
            .run(&current)
            .map_err(|err| map_ir_error_to_pjrt(&err))?;
        verify_module(&current).map_err(|err| map_ir_error_to_pjrt(&err))?;
        let out_sha = sha256(emit_mlir(&current).as_bytes());
        pass_records.push(PassRecord {
            pass_name: pass.name().to_string(),
            output_ir_sha256: out_sha,
            observed_max_ulp: 0,
            signed_zero_preserved: true,
            nan_preserved: true,
            subnormals_preserved: true,
        });
    }

    let contract_dtype = current
        .outputs
        .first()
        .and_then(|id| current.type_of(*id))
        .map_or(DType::F32, |ty| ty.dtype);

    let contract = PrecisionContract {
        dtype: contract_dtype,
        max_ulp: 0,
        preserve_signed_zero: true,
        preserve_nan: true,
        preserve_subnormals: true,
        allow_fast_math: false,
    };

    let receipt =
        CompilationReceipt::build(source_ir_sha256, mesh_sha256, contract, &pass_records, None)
            .map_err(|_| PJRT_Error_Code::Internal)?;
    receipt.verify().map_err(|_| PJRT_Error_Code::Internal)?;

    let plan = CompiledPlan::from_module(&current)?;
    Ok(ExecutablePayload {
        receipt_sha256: receipt.receipt_sha256,
        plan,
    })
}

impl CompiledPlan {
    pub(crate) fn from_module(module: &Module) -> Result<Self, PJRT_Error_Code> {
        let mut slot_of = BTreeMap::new();
        let mut slots = Vec::with_capacity(module.inputs.len() + module.ops.len());

        for arg in &module.inputs {
            let (rank, dims) = pack_dims(arg.ty.dims())?;
            let byte_len = arg
                .ty
                .shape
                .checked_byte_len(arg.ty.dtype)
                .map_err(|_| PJRT_Error_Code::InvalidArgument)?;
            let idx = slots.len();
            slot_of.insert(arg.id, idx);
            slots.push(SlotSpec {
                dtype: arg.ty.dtype,
                rank,
                dims,
                byte_len,
                align: arg.ty.dtype.byte_width(),
            });
        }

        let mut sharding_of = BTreeMap::new();
        for arg in &module.inputs {
            sharding_of.insert(arg.id, arg.sharding.clone());
        }
        for op in &module.ops {
            sharding_of.insert(op.result, op.sharding.clone());
        }

        let mut ops = Vec::with_capacity(module.ops.len());
        for op in &module.ops {
            let (rank, dims) = pack_dims(op.ty.dims())?;
            let byte_len = op
                .ty
                .shape
                .checked_byte_len(op.ty.dtype)
                .map_err(|_| PJRT_Error_Code::InvalidArgument)?;
            let num_elems = op
                .ty
                .shape
                .checked_num_elements()
                .map_err(|_| PJRT_Error_Code::InvalidArgument)?;
            let out_slot = slots.len();
            slot_of.insert(op.result, out_slot);
            slots.push(SlotSpec {
                dtype: op.ty.dtype,
                rank,
                dims,
                byte_len,
                align: op.ty.dtype.byte_width(),
            });

            let lookup = |id| {
                slot_of
                    .get(&id)
                    .copied()
                    .ok_or(PJRT_Error_Code::InvalidArgument)
            };

            let kind = match &op.op {
                OpKind::Constant { value } => PlanOpKind::Constant {
                    bytes: literal_to_ne_bytes(value),
                },
                OpKind::Abs { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Abs,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Negate { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Negate,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Sqrt { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Sqrt,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Exponential { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Exp,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Log { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Log,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Sine { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Sin,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Cosine { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Cos,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Tanh { input } => PlanOpKind::Unary {
                    kind: UnaryOpKind::Tanh,
                    input: lookup(*input)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Convert { input } => {
                    let in_slot = lookup(*input)?;
                    PlanOpKind::Convert {
                        input: in_slot,
                        src_dtype: slots[in_slot].dtype,
                        dst_dtype: op.ty.dtype,
                        len: num_elems,
                    }
                }
                OpKind::Add { lhs, rhs } => PlanOpKind::Binary {
                    kind: BinaryOpKind::Add,
                    lhs: lookup(*lhs)?,
                    rhs: lookup(*rhs)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Subtract { lhs, rhs } => PlanOpKind::Binary {
                    kind: BinaryOpKind::Subtract,
                    lhs: lookup(*lhs)?,
                    rhs: lookup(*rhs)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Multiply { lhs, rhs } => PlanOpKind::Binary {
                    kind: BinaryOpKind::Multiply,
                    lhs: lookup(*lhs)?,
                    rhs: lookup(*rhs)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Divide { lhs, rhs } => PlanOpKind::Binary {
                    kind: BinaryOpKind::Divide,
                    lhs: lookup(*lhs)?,
                    rhs: lookup(*rhs)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Maximum { lhs, rhs } => PlanOpKind::Binary {
                    kind: BinaryOpKind::Maximum,
                    lhs: lookup(*lhs)?,
                    rhs: lookup(*rhs)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Minimum { lhs, rhs } => PlanOpKind::Binary {
                    kind: BinaryOpKind::Minimum,
                    lhs: lookup(*lhs)?,
                    rhs: lookup(*rhs)?,
                    dtype: op.ty.dtype,
                    len: num_elems,
                },
                OpKind::Reshape { input }
                | OpKind::SdyShardingConstraint { input, .. }
                | OpKind::SdyReshard { input, .. }
                | OpKind::SdyAllGather { input, .. } => PlanOpKind::Copy {
                    input: lookup(*input)?,
                },
                OpKind::SdyAllReduce { input, axes, kind }
                | OpKind::SdyReduceScatter {
                    input, axes, kind, ..
                } => {
                    let in_slot = lookup(*input)?;
                    let in_sharding = sharding_of.get(input).and_then(|s| s.as_ref());
                    let unreduced = in_sharding.map_or(&[][..], |s| s.unreduced_axes.as_slice());
                    let mesh_name = op
                        .sharding
                        .as_ref()
                        .map(|s| s.mesh_name.as_str())
                        .or_else(|| in_sharding.map(|s| s.mesh_name.as_str()));
                    let mut extra_factor = 1usize;
                    if let Some(mname) = mesh_name {
                        if let Some(mesh) = module.meshes.iter().find(|m| m.name == mname) {
                            for ax in axes {
                                if !unreduced.contains(ax) {
                                    if let Some(sz) = mesh.axis_size(ax) {
                                        extra_factor = extra_factor.saturating_mul(sz);
                                    }
                                }
                            }
                        }
                    }
                    if extra_factor <= 1 {
                        PlanOpKind::Copy { input: in_slot }
                    } else {
                        PlanOpKind::FoldCollective {
                            input: in_slot,
                            extra_factor,
                            kind: *kind,
                            dtype: op.ty.dtype,
                            len: num_elems,
                        }
                    }
                }
                OpKind::BroadcastInDim {
                    input,
                    broadcast_dimensions,
                } => {
                    let in_slot = lookup(*input)?;
                    let (_, bdims) = pack_dims(broadcast_dimensions)?;
                    PlanOpKind::BroadcastInDim {
                        input: in_slot,
                        in_dims: slots[in_slot].dims,
                        in_rank: slots[in_slot].rank,
                        out_dims: dims,
                        out_rank: rank,
                        broadcast_dims: bdims,
                        dtype: op.ty.dtype,
                    }
                }
                OpKind::Transpose { input, permutation } => {
                    let in_slot = lookup(*input)?;
                    let (_, perm) = pack_dims(permutation)?;
                    PlanOpKind::Transpose {
                        input: in_slot,
                        in_dims: slots[in_slot].dims,
                        in_rank: slots[in_slot].rank,
                        out_dims: dims,
                        out_rank: rank,
                        permutation: perm,
                        dtype: op.ty.dtype,
                    }
                }
                OpKind::Reduce {
                    input,
                    dimensions,
                    kind,
                } => {
                    let in_slot = lookup(*input)?;
                    let in_rank = slots[in_slot].rank;
                    if dimensions.is_empty() {
                        PlanOpKind::Copy { input: in_slot }
                    } else {
                        let (reduced_count, reduced_dims) = pack_dims(dimensions)?;
                        let mut surviving_dims = [0usize; PJRT_MAX_RANK];
                        let mut surviving_count = 0usize;
                        for d in 0..in_rank {
                            if !dimensions.contains(&d) {
                                surviving_dims[surviving_count] = d;
                                surviving_count += 1;
                            }
                        }
                        PlanOpKind::Reduce {
                            input: in_slot,
                            in_dims: slots[in_slot].dims,
                            in_rank,
                            out_dims: dims,
                            out_rank: rank,
                            reduced_dims,
                            reduced_count,
                            surviving_dims,
                            surviving_count,
                            kind: *kind,
                            dtype: op.ty.dtype,
                        }
                    }
                }
                OpKind::DotGeneral {
                    lhs,
                    rhs,
                    lhs_batching_dims,
                    rhs_batching_dims,
                    lhs_contracting_dims,
                    rhs_contracting_dims,
                } => {
                    let l_slot = lookup(*lhs)?;
                    let r_slot = lookup(*rhs)?;
                    let l_rank = slots[l_slot].rank;
                    let r_rank = slots[r_slot].rank;
                    let (batch_count, batch_l) = pack_dims(lhs_batching_dims)?;
                    let (_, batch_r) = pack_dims(rhs_batching_dims)?;
                    let (contract_count, contract_l) = pack_dims(lhs_contracting_dims)?;
                    let (_, contract_r) = pack_dims(rhs_contracting_dims)?;

                    let mut non_l = [0usize; PJRT_MAX_RANK];
                    let mut non_l_count = 0usize;
                    for d in 0..l_rank {
                        if !lhs_batching_dims.contains(&d) && !lhs_contracting_dims.contains(&d) {
                            non_l[non_l_count] = d;
                            non_l_count += 1;
                        }
                    }

                    let mut non_r = [0usize; PJRT_MAX_RANK];
                    let mut non_r_count = 0usize;
                    for d in 0..r_rank {
                        if !rhs_batching_dims.contains(&d) && !rhs_contracting_dims.contains(&d) {
                            non_r[non_r_count] = d;
                            non_r_count += 1;
                        }
                    }

                    PlanOpKind::DotGeneral(Box::new(DotGeneralSpec {
                        lhs: l_slot,
                        rhs: r_slot,
                        l_dims: slots[l_slot].dims,
                        l_rank,
                        r_dims: slots[r_slot].dims,
                        r_rank,
                        out_dims: dims,
                        out_rank: rank,
                        batch_l,
                        batch_r,
                        batch_count,
                        non_l,
                        non_l_count,
                        non_r,
                        non_r_count,
                        contract_l,
                        contract_r,
                        contract_count,
                        dtype: op.ty.dtype,
                    }))
                }
            };

            ops.push(PlanOp { out_slot, kind });
        }

        let mut output_slots = Vec::with_capacity(module.outputs.len());
        for &id in &module.outputs {
            output_slots.push(
                slot_of
                    .get(&id)
                    .copied()
                    .ok_or(PJRT_Error_Code::InvalidArgument)?,
            );
        }

        Ok(Self {
            num_inputs: module.inputs.len(),
            slots,
            ops,
            output_slots,
        })
    }
}

/// Evaluates a single [`PlanOpKind`] reading strictly from disjoint input slots and writing into
/// `out` without performing any heap allocations.
pub(crate) fn eval_plan_op<'a, F>(
    kind: &PlanOpKind,
    read_slot: F,
    out: &mut [u8],
) -> Result<(), PJRT_Error_Code>
where
    F: Fn(usize) -> &'a [u8],
{
    match kind {
        PlanOpKind::Constant { bytes } => {
            if out.len() != bytes.len() {
                return Err(PJRT_Error_Code::Internal);
            }
            out.copy_from_slice(bytes);
            Ok(())
        }
        PlanOpKind::Copy { input } => {
            let src = read_slot(*input);
            if out.len() != src.len() {
                return Err(PJRT_Error_Code::Internal);
            }
            out.copy_from_slice(src);
            Ok(())
        }
        PlanOpKind::Unary {
            kind,
            input,
            dtype,
            len,
        } => eval_unary_bytes(*kind, read_slot(*input), out, *dtype, *len),
        PlanOpKind::Convert {
            input,
            src_dtype,
            dst_dtype,
            len,
        } => eval_convert_bytes(read_slot(*input), out, *src_dtype, *dst_dtype, *len),
        PlanOpKind::Binary {
            kind,
            lhs,
            rhs,
            dtype,
            len,
        } => eval_binary_bytes(*kind, read_slot(*lhs), read_slot(*rhs), out, *dtype, *len),
        PlanOpKind::FoldCollective {
            input,
            extra_factor,
            kind,
            dtype,
            len,
        } => eval_fold_bytes(read_slot(*input), out, *extra_factor, *kind, *dtype, *len),
        PlanOpKind::BroadcastInDim {
            input,
            in_dims,
            in_rank,
            out_dims,
            out_rank,
            broadcast_dims,
            dtype,
        } => eval_broadcast_bytes(
            read_slot(*input),
            out,
            &in_dims[..*in_rank],
            &out_dims[..*out_rank],
            &broadcast_dims[..*in_rank],
            *dtype,
        ),
        PlanOpKind::Transpose {
            input,
            in_dims,
            in_rank,
            out_dims,
            out_rank,
            permutation,
            dtype,
        } => eval_transpose_bytes(
            read_slot(*input),
            out,
            &in_dims[..*in_rank],
            &out_dims[..*out_rank],
            &permutation[..*out_rank],
            *dtype,
        ),
        PlanOpKind::Reduce {
            input,
            in_dims,
            in_rank,
            out_dims,
            out_rank,
            reduced_dims,
            reduced_count,
            surviving_dims,
            surviving_count,
            kind,
            dtype,
        } => eval_reduce_bytes(
            read_slot(*input),
            out,
            &in_dims[..*in_rank],
            &out_dims[..*out_rank],
            &reduced_dims[..*reduced_count],
            &surviving_dims[..*surviving_count],
            *kind,
            *dtype,
        ),
        PlanOpKind::DotGeneral(spec) => eval_dot_general_bytes(
            read_slot(spec.lhs),
            read_slot(spec.rhs),
            out,
            &spec.l_dims[..spec.l_rank],
            &spec.r_dims[..spec.r_rank],
            &spec.out_dims[..spec.out_rank],
            &spec.batch_l[..spec.batch_count],
            &spec.batch_r[..spec.batch_count],
            &spec.non_l[..spec.non_l_count],
            &spec.non_r[..spec.non_r_count],
            &spec.contract_l[..spec.contract_count],
            &spec.contract_r[..spec.contract_count],
            spec.dtype,
        ),
    }
}

#[inline]
fn ieee_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return a + 0.0;
    }
    if b.is_nan() {
        return b + 0.0;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0_f32
        } else {
            -0.0_f32
        };
    }
    if a >= b {
        a
    } else {
        b
    }
}

#[inline]
fn ieee_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return a + 0.0;
    }
    if b.is_nan() {
        return b + 0.0;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0_f32
        } else {
            0.0_f32
        };
    }
    if a <= b {
        a
    } else {
        b
    }
}

#[inline]
fn ieee_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return a + 0.0;
    }
    if b.is_nan() {
        return b + 0.0;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0_f64
        } else {
            -0.0_f64
        };
    }
    if a >= b {
        a
    } else {
        b
    }
}

#[inline]
fn ieee_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return a + 0.0;
    }
    if b.is_nan() {
        return b + 0.0;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0_f64
        } else {
            0.0_f64
        };
    }
    if a <= b {
        a
    } else {
        b
    }
}

#[inline]
fn apply_unary_f32(v: f32, op: UnaryOpKind) -> f32 {
    match op {
        UnaryOpKind::Abs => v.abs(),
        UnaryOpKind::Negate => -v,
        UnaryOpKind::Sqrt => v.sqrt(),
        UnaryOpKind::Exp => v.exp(),
        UnaryOpKind::Log => v.ln(),
        UnaryOpKind::Sin => v.sin(),
        UnaryOpKind::Cos => v.cos(),
        UnaryOpKind::Tanh => v.tanh(),
    }
}

#[inline]
fn apply_unary_f64(v: f64, op: UnaryOpKind) -> f64 {
    match op {
        UnaryOpKind::Abs => v.abs(),
        UnaryOpKind::Negate => -v,
        UnaryOpKind::Sqrt => v.sqrt(),
        UnaryOpKind::Exp => v.exp(),
        UnaryOpKind::Log => v.ln(),
        UnaryOpKind::Sin => v.sin(),
        UnaryOpKind::Cos => v.cos(),
        UnaryOpKind::Tanh => v.tanh(),
    }
}

#[inline]
fn apply_binary_f32(a: f32, b: f32, op: BinaryOpKind) -> f32 {
    match op {
        BinaryOpKind::Add => a + b,
        BinaryOpKind::Subtract => a - b,
        BinaryOpKind::Multiply => a * b,
        BinaryOpKind::Divide => a / b,
        BinaryOpKind::Maximum => ieee_max_f32(a, b),
        BinaryOpKind::Minimum => ieee_min_f32(a, b),
    }
}

#[inline]
fn apply_binary_f64(a: f64, b: f64, op: BinaryOpKind) -> f64 {
    match op {
        BinaryOpKind::Add => a + b,
        BinaryOpKind::Subtract => a - b,
        BinaryOpKind::Multiply => a * b,
        BinaryOpKind::Divide => a / b,
        BinaryOpKind::Maximum => ieee_max_f64(a, b),
        BinaryOpKind::Minimum => ieee_min_f64(a, b),
    }
}

#[derive(Clone, Copy)]
enum ElemScalar {
    F16(u16),
    BF16(u16),
    F32(f32),
    F64(f64),
    I32(i32),
    I64(i64),
}

fn read_elem_scalar(bytes: &[u8], idx: usize, dtype: DType) -> Result<ElemScalar, PJRT_Error_Code> {
    let w = dtype.byte_width();
    let off = idx * w;
    let slice = &bytes[off..off + w];
    Ok(match dtype {
        DType::F16 => ElemScalar::F16(u16::from_ne_bytes([slice[0], slice[1]])),
        DType::BF16 => ElemScalar::BF16(u16::from_ne_bytes([slice[0], slice[1]])),
        DType::F32 => ElemScalar::F32(f32::from_bits(u32::from_ne_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::F64 => ElemScalar::F64(f64::from_bits(u64::from_ne_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))),
        DType::I32 => ElemScalar::I32(i32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]])),
        DType::I64 => ElemScalar::I64(i64::from_ne_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])),
        DType::Bool => return Err(PJRT_Error_Code::InvalidArgument),
    })
}

fn write_elem_scalar(out: &mut [u8], idx: usize, val: ElemScalar) {
    match val {
        ElemScalar::F16(b) | ElemScalar::BF16(b) => {
            let off = idx * 2;
            out[off..off + 2].copy_from_slice(&b.to_ne_bytes());
        }
        ElemScalar::F32(v) => {
            let off = idx * 4;
            out[off..off + 4].copy_from_slice(&v.to_bits().to_ne_bytes());
        }
        ElemScalar::F64(v) => {
            let off = idx * 8;
            out[off..off + 8].copy_from_slice(&v.to_bits().to_ne_bytes());
        }
        ElemScalar::I32(v) => {
            let off = idx * 4;
            out[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        ElemScalar::I64(v) => {
            let off = idx * 8;
            out[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        }
    }
}

fn scalar_mul(a: ElemScalar, b: ElemScalar) -> ElemScalar {
    match (a, b) {
        (ElemScalar::F16(x), ElemScalar::F16(y)) => {
            ElemScalar::F16(f32_to_f16_bits_rne(f16_bits_to_f32(x) * f16_bits_to_f32(y)))
        }
        (ElemScalar::BF16(x), ElemScalar::BF16(y)) => ElemScalar::BF16(f32_to_bf16_bits_rne(
            bf16_bits_to_f32(x) * bf16_bits_to_f32(y),
        )),
        (ElemScalar::F32(x), ElemScalar::F32(y)) => ElemScalar::F32(x * y),
        (ElemScalar::F64(x), ElemScalar::F64(y)) => ElemScalar::F64(x * y),
        (ElemScalar::I32(x), ElemScalar::I32(y)) => ElemScalar::I32(x.wrapping_mul(y)),
        (ElemScalar::I64(x), ElemScalar::I64(y)) => ElemScalar::I64(x.wrapping_mul(y)),
        _ => unreachable!("matching dtypes checked"),
    }
}

fn scalar_reduce(kind: ReduceKind, a: ElemScalar, b: ElemScalar) -> ElemScalar {
    match (a, b) {
        (ElemScalar::F16(x), ElemScalar::F16(y)) => {
            let fx = f16_bits_to_f32(x);
            let fy = f16_bits_to_f32(y);
            let res = match kind {
                ReduceKind::Add => fx + fy,
                ReduceKind::Multiply => fx * fy,
                ReduceKind::Maximum => ieee_max_f32(fx, fy),
                ReduceKind::Minimum => ieee_min_f32(fx, fy),
            };
            ElemScalar::F16(f32_to_f16_bits_rne(res))
        }
        (ElemScalar::BF16(x), ElemScalar::BF16(y)) => {
            let fx = bf16_bits_to_f32(x);
            let fy = bf16_bits_to_f32(y);
            let res = match kind {
                ReduceKind::Add => fx + fy,
                ReduceKind::Multiply => fx * fy,
                ReduceKind::Maximum => ieee_max_f32(fx, fy),
                ReduceKind::Minimum => ieee_min_f32(fx, fy),
            };
            ElemScalar::BF16(f32_to_bf16_bits_rne(res))
        }
        (ElemScalar::F32(x), ElemScalar::F32(y)) => ElemScalar::F32(match kind {
            ReduceKind::Add => x + y,
            ReduceKind::Multiply => x * y,
            ReduceKind::Maximum => ieee_max_f32(x, y),
            ReduceKind::Minimum => ieee_min_f32(x, y),
        }),
        (ElemScalar::F64(x), ElemScalar::F64(y)) => ElemScalar::F64(match kind {
            ReduceKind::Add => x + y,
            ReduceKind::Multiply => x * y,
            ReduceKind::Maximum => ieee_max_f64(x, y),
            ReduceKind::Minimum => ieee_min_f64(x, y),
        }),
        (ElemScalar::I32(x), ElemScalar::I32(y)) => ElemScalar::I32(match kind {
            ReduceKind::Add => x.wrapping_add(y),
            ReduceKind::Multiply => x.wrapping_mul(y),
            ReduceKind::Maximum => x.max(y),
            ReduceKind::Minimum => x.min(y),
        }),
        (ElemScalar::I64(x), ElemScalar::I64(y)) => ElemScalar::I64(match kind {
            ReduceKind::Add => x.wrapping_add(y),
            ReduceKind::Multiply => x.wrapping_mul(y),
            ReduceKind::Maximum => x.max(y),
            ReduceKind::Minimum => x.min(y),
        }),
        _ => unreachable!("matching dtypes checked"),
    }
}

fn eval_unary_bytes(
    kind: UnaryOpKind,
    input: &[u8],
    out: &mut [u8],
    dtype: DType,
    len: usize,
) -> Result<(), PJRT_Error_Code> {
    match dtype {
        DType::F16 => {
            for i in 0..len {
                let bits = u16::from_ne_bytes([input[i * 2], input[i * 2 + 1]]);
                let res = f32_to_f16_bits_rne(apply_unary_f32(f16_bits_to_f32(bits), kind));
                out[i * 2..i * 2 + 2].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::BF16 => {
            for i in 0..len {
                let bits = u16::from_ne_bytes([input[i * 2], input[i * 2 + 1]]);
                let res = f32_to_bf16_bits_rne(apply_unary_f32(bf16_bits_to_f32(bits), kind));
                out[i * 2..i * 2 + 2].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::F32 => {
            for i in 0..len {
                let bits = u32::from_ne_bytes([
                    input[i * 4],
                    input[i * 4 + 1],
                    input[i * 4 + 2],
                    input[i * 4 + 3],
                ]);
                let res = apply_unary_f32(f32::from_bits(bits), kind).to_bits();
                out[i * 4..i * 4 + 4].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::F64 => {
            for i in 0..len {
                let off = i * 8;
                let bits = u64::from_ne_bytes([
                    input[off],
                    input[off + 1],
                    input[off + 2],
                    input[off + 3],
                    input[off + 4],
                    input[off + 5],
                    input[off + 6],
                    input[off + 7],
                ]);
                let res = apply_unary_f64(f64::from_bits(bits), kind).to_bits();
                out[off..off + 8].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::I32 => {
            for i in 0..len {
                let x = i32::from_ne_bytes([
                    input[i * 4],
                    input[i * 4 + 1],
                    input[i * 4 + 2],
                    input[i * 4 + 3],
                ]);
                let res = match kind {
                    UnaryOpKind::Abs => x.wrapping_abs(),
                    UnaryOpKind::Negate => x.wrapping_neg(),
                    _ => return Err(PJRT_Error_Code::InvalidArgument),
                };
                out[i * 4..i * 4 + 4].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::I64 => {
            for i in 0..len {
                let off = i * 8;
                let x = i64::from_ne_bytes([
                    input[off],
                    input[off + 1],
                    input[off + 2],
                    input[off + 3],
                    input[off + 4],
                    input[off + 5],
                    input[off + 6],
                    input[off + 7],
                ]);
                let res = match kind {
                    UnaryOpKind::Abs => x.wrapping_abs(),
                    UnaryOpKind::Negate => x.wrapping_neg(),
                    _ => return Err(PJRT_Error_Code::InvalidArgument),
                };
                out[off..off + 8].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::Bool => return Err(PJRT_Error_Code::InvalidArgument),
    }
    Ok(())
}

fn eval_convert_bytes(
    input: &[u8],
    out: &mut [u8],
    src_dtype: DType,
    dst_dtype: DType,
    len: usize,
) -> Result<(), PJRT_Error_Code> {
    if src_dtype == dst_dtype {
        out.copy_from_slice(input);
        return Ok(());
    }
    for i in 0..len {
        let as_f64 = match src_dtype {
            DType::F16 => f64::from(f16_bits_to_f32(u16::from_ne_bytes([
                input[i * 2],
                input[i * 2 + 1],
            ]))),
            DType::BF16 => f64::from(bf16_bits_to_f32(u16::from_ne_bytes([
                input[i * 2],
                input[i * 2 + 1],
            ]))),
            DType::F32 => f64::from(f32::from_bits(u32::from_ne_bytes([
                input[i * 4],
                input[i * 4 + 1],
                input[i * 4 + 2],
                input[i * 4 + 3],
            ]))),
            DType::F64 => {
                let off = i * 8;
                f64::from_bits(u64::from_ne_bytes([
                    input[off],
                    input[off + 1],
                    input[off + 2],
                    input[off + 3],
                    input[off + 4],
                    input[off + 5],
                    input[off + 6],
                    input[off + 7],
                ]))
            }
            DType::I32 => f64::from(i32::from_ne_bytes([
                input[i * 4],
                input[i * 4 + 1],
                input[i * 4 + 2],
                input[i * 4 + 3],
            ])),
            DType::I64 => {
                let off = i * 8;
                i64::from_ne_bytes([
                    input[off],
                    input[off + 1],
                    input[off + 2],
                    input[off + 3],
                    input[off + 4],
                    input[off + 5],
                    input[off + 6],
                    input[off + 7],
                ]) as f64
            }
            DType::Bool => {
                if input[i] == 0 {
                    0.0
                } else {
                    1.0
                }
            }
        };

        match dst_dtype {
            DType::F16 => {
                let b = f32_to_f16_bits_rne(as_f64 as f32);
                out[i * 2..i * 2 + 2].copy_from_slice(&b.to_ne_bytes());
            }
            DType::BF16 => {
                let b = f32_to_bf16_bits_rne(as_f64 as f32);
                out[i * 2..i * 2 + 2].copy_from_slice(&b.to_ne_bytes());
            }
            DType::F32 => {
                let b = (as_f64 as f32).to_bits();
                out[i * 4..i * 4 + 4].copy_from_slice(&b.to_ne_bytes());
            }
            DType::F64 => {
                let off = i * 8;
                out[off..off + 8].copy_from_slice(&as_f64.to_bits().to_ne_bytes());
            }
            DType::I32 => {
                let v = match src_dtype {
                    DType::I64 => {
                        let off = i * 8;
                        i64::from_ne_bytes([
                            input[off],
                            input[off + 1],
                            input[off + 2],
                            input[off + 3],
                            input[off + 4],
                            input[off + 5],
                            input[off + 6],
                            input[off + 7],
                        ]) as i32
                    }
                    DType::Bool => i32::from(input[i]),
                    _ => as_f64 as i32,
                };
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
            DType::I64 => {
                let off = i * 8;
                let v = match src_dtype {
                    DType::I32 => i64::from(i32::from_ne_bytes([
                        input[i * 4],
                        input[i * 4 + 1],
                        input[i * 4 + 2],
                        input[i * 4 + 3],
                    ])),
                    DType::Bool => i64::from(input[i]),
                    _ => as_f64 as i64,
                };
                out[off..off + 8].copy_from_slice(&v.to_ne_bytes());
            }
            DType::Bool => {
                out[i] = match src_dtype {
                    DType::I32 => u8::from(
                        i32::from_ne_bytes([
                            input[i * 4],
                            input[i * 4 + 1],
                            input[i * 4 + 2],
                            input[i * 4 + 3],
                        ]) != 0,
                    ),
                    DType::I64 => {
                        let off = i * 8;
                        u8::from(
                            i64::from_ne_bytes([
                                input[off],
                                input[off + 1],
                                input[off + 2],
                                input[off + 3],
                                input[off + 4],
                                input[off + 5],
                                input[off + 6],
                                input[off + 7],
                            ]) != 0,
                        )
                    }
                    _ => u8::from(as_f64 != 0.0),
                };
            }
        }
    }
    Ok(())
}

fn eval_binary_bytes(
    kind: BinaryOpKind,
    lhs: &[u8],
    rhs: &[u8],
    out: &mut [u8],
    dtype: DType,
    len: usize,
) -> Result<(), PJRT_Error_Code> {
    match dtype {
        DType::F16 => {
            for i in 0..len {
                let a = f16_bits_to_f32(u16::from_ne_bytes([lhs[i * 2], lhs[i * 2 + 1]]));
                let b = f16_bits_to_f32(u16::from_ne_bytes([rhs[i * 2], rhs[i * 2 + 1]]));
                let res = f32_to_f16_bits_rne(apply_binary_f32(a, b, kind));
                out[i * 2..i * 2 + 2].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::BF16 => {
            for i in 0..len {
                let a = bf16_bits_to_f32(u16::from_ne_bytes([lhs[i * 2], lhs[i * 2 + 1]]));
                let b = bf16_bits_to_f32(u16::from_ne_bytes([rhs[i * 2], rhs[i * 2 + 1]]));
                let res = f32_to_bf16_bits_rne(apply_binary_f32(a, b, kind));
                out[i * 2..i * 2 + 2].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::F32 => {
            for i in 0..len {
                let off = i * 4;
                let a = f32::from_bits(u32::from_ne_bytes([
                    lhs[off],
                    lhs[off + 1],
                    lhs[off + 2],
                    lhs[off + 3],
                ]));
                let b = f32::from_bits(u32::from_ne_bytes([
                    rhs[off],
                    rhs[off + 1],
                    rhs[off + 2],
                    rhs[off + 3],
                ]));
                let res = apply_binary_f32(a, b, kind).to_bits();
                out[off..off + 4].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::F64 => {
            for i in 0..len {
                let off = i * 8;
                let a = f64::from_bits(u64::from_ne_bytes([
                    lhs[off],
                    lhs[off + 1],
                    lhs[off + 2],
                    lhs[off + 3],
                    lhs[off + 4],
                    lhs[off + 5],
                    lhs[off + 6],
                    lhs[off + 7],
                ]));
                let b = f64::from_bits(u64::from_ne_bytes([
                    rhs[off],
                    rhs[off + 1],
                    rhs[off + 2],
                    rhs[off + 3],
                    rhs[off + 4],
                    rhs[off + 5],
                    rhs[off + 6],
                    rhs[off + 7],
                ]));
                let res = apply_binary_f64(a, b, kind).to_bits();
                out[off..off + 8].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::I32 => {
            for i in 0..len {
                let off = i * 4;
                let a = i32::from_ne_bytes([lhs[off], lhs[off + 1], lhs[off + 2], lhs[off + 3]]);
                let b = i32::from_ne_bytes([rhs[off], rhs[off + 1], rhs[off + 2], rhs[off + 3]]);
                let res = match kind {
                    BinaryOpKind::Add => a.wrapping_add(b),
                    BinaryOpKind::Subtract => a.wrapping_sub(b),
                    BinaryOpKind::Multiply => a.wrapping_mul(b),
                    BinaryOpKind::Divide => {
                        if b == 0 {
                            return Err(PJRT_Error_Code::InvalidArgument);
                        }
                        a.wrapping_div(b)
                    }
                    BinaryOpKind::Maximum => a.max(b),
                    BinaryOpKind::Minimum => a.min(b),
                };
                out[off..off + 4].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::I64 => {
            for i in 0..len {
                let off = i * 8;
                let a = i64::from_ne_bytes([
                    lhs[off],
                    lhs[off + 1],
                    lhs[off + 2],
                    lhs[off + 3],
                    lhs[off + 4],
                    lhs[off + 5],
                    lhs[off + 6],
                    lhs[off + 7],
                ]);
                let b = i64::from_ne_bytes([
                    rhs[off],
                    rhs[off + 1],
                    rhs[off + 2],
                    rhs[off + 3],
                    rhs[off + 4],
                    rhs[off + 5],
                    rhs[off + 6],
                    rhs[off + 7],
                ]);
                let res = match kind {
                    BinaryOpKind::Add => a.wrapping_add(b),
                    BinaryOpKind::Subtract => a.wrapping_sub(b),
                    BinaryOpKind::Multiply => a.wrapping_mul(b),
                    BinaryOpKind::Divide => {
                        if b == 0 {
                            return Err(PJRT_Error_Code::InvalidArgument);
                        }
                        a.wrapping_div(b)
                    }
                    BinaryOpKind::Maximum => a.max(b),
                    BinaryOpKind::Minimum => a.min(b),
                };
                out[off..off + 8].copy_from_slice(&res.to_ne_bytes());
            }
        }
        DType::Bool => return Err(PJRT_Error_Code::InvalidArgument),
    }
    Ok(())
}

fn eval_fold_bytes(
    input: &[u8],
    out: &mut [u8],
    extra_factor: usize,
    kind: ReduceKind,
    dtype: DType,
    len: usize,
) -> Result<(), PJRT_Error_Code> {
    for i in 0..len {
        let base = read_elem_scalar(input, i, dtype)?;
        let mut acc = base;
        for _ in 1..extra_factor {
            acc = scalar_reduce(kind, acc, base);
        }
        write_elem_scalar(out, i, acc);
    }
    Ok(())
}

fn compute_strides(dims: &[usize]) -> [usize; PJRT_MAX_RANK] {
    let mut strides = [1usize; PJRT_MAX_RANK];
    let mut stride = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] = stride;
        stride *= dims[i];
    }
    strides
}

fn eval_broadcast_bytes(
    input: &[u8],
    out: &mut [u8],
    in_dims: &[usize],
    out_dims: &[usize],
    broadcast_dims: &[usize],
    dtype: DType,
) -> Result<(), PJRT_Error_Code> {
    let w = dtype.byte_width();
    let in_strides = compute_strides(in_dims);
    let out_elems: usize = out_dims.iter().copied().product();
    let mut out_coords = [0usize; PJRT_MAX_RANK];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_dims.len()).rev() {
            out_coords[d] = rem % out_dims[d];
            rem /= out_dims[d];
        }
        let mut in_linear = 0usize;
        for (in_ax, &out_ax) in broadcast_dims.iter().enumerate() {
            let coord = if in_dims[in_ax] == 1 {
                0
            } else {
                out_coords[out_ax]
            };
            in_linear += coord * in_strides[in_ax];
        }
        out[linear * w..(linear + 1) * w]
            .copy_from_slice(&input[in_linear * w..(in_linear + 1) * w]);
    }
    Ok(())
}

fn eval_transpose_bytes(
    input: &[u8],
    out: &mut [u8],
    in_dims: &[usize],
    out_dims: &[usize],
    permutation: &[usize],
    dtype: DType,
) -> Result<(), PJRT_Error_Code> {
    let w = dtype.byte_width();
    let in_strides = compute_strides(in_dims);
    let out_elems: usize = out_dims.iter().copied().product();
    let mut out_coords = [0usize; PJRT_MAX_RANK];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_dims.len()).rev() {
            out_coords[d] = rem % out_dims[d];
            rem /= out_dims[d];
        }
        let mut in_linear = 0usize;
        for (out_d, &in_d) in permutation.iter().enumerate() {
            in_linear += out_coords[out_d] * in_strides[in_d];
        }
        out[linear * w..(linear + 1) * w]
            .copy_from_slice(&input[in_linear * w..(in_linear + 1) * w]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_reduce_bytes(
    input: &[u8],
    out: &mut [u8],
    in_dims: &[usize],
    out_dims: &[usize],
    reduced_dims: &[usize],
    surviving_dims: &[usize],
    kind: ReduceKind,
    dtype: DType,
) -> Result<(), PJRT_Error_Code> {
    let in_strides = compute_strides(in_dims);
    let out_elems: usize = out_dims.iter().copied().product();
    let red_total: usize = reduced_dims.iter().map(|&d| in_dims[d]).product();
    let mut out_coords = [0usize; PJRT_MAX_RANK];
    let mut r_coords = [0usize; PJRT_MAX_RANK];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_dims.len()).rev() {
            out_coords[d] = rem % out_dims[d];
            rem /= out_dims[d];
        }
        let mut base = 0usize;
        for (out_d, &in_d) in surviving_dims.iter().enumerate() {
            base += out_coords[out_d] * in_strides[in_d];
        }
        let mut acc: Option<ElemScalar> = None;
        for r_lin in 0..red_total {
            let mut r_rem = r_lin;
            for d in (0..reduced_dims.len()).rev() {
                let sz = in_dims[reduced_dims[d]];
                r_coords[d] = r_rem % sz;
                r_rem /= sz;
            }
            let mut idx = base;
            for (r_i, &in_d) in reduced_dims.iter().enumerate() {
                idx += r_coords[r_i] * in_strides[in_d];
            }
            let val = read_elem_scalar(input, idx, dtype)?;
            acc = Some(match acc {
                None => val,
                Some(prev) => scalar_reduce(kind, prev, val),
            });
        }
        if let Some(res) = acc {
            write_elem_scalar(out, linear, res);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_dot_general_bytes(
    lhs: &[u8],
    rhs: &[u8],
    out: &mut [u8],
    l_dims: &[usize],
    r_dims: &[usize],
    out_dims: &[usize],
    batch_l: &[usize],
    batch_r: &[usize],
    non_l: &[usize],
    non_r: &[usize],
    contract_l: &[usize],
    contract_r: &[usize],
    dtype: DType,
) -> Result<(), PJRT_Error_Code> {
    let l_strides = compute_strides(l_dims);
    let r_strides = compute_strides(r_dims);
    let out_elems: usize = out_dims.iter().copied().product();
    let mut contract_total = 1usize;
    for &lc in contract_l {
        contract_total *= l_dims[lc];
    }

    let mut out_coords = [0usize; PJRT_MAX_RANK];
    let mut k_coords = [0usize; PJRT_MAX_RANK];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_dims.len()).rev() {
            out_coords[d] = rem % out_dims[d];
            rem /= out_dims[d];
        }
        let mut l_base = 0usize;
        let mut r_base = 0usize;
        let mut pos = 0usize;
        for (&lb, &rb) in batch_l.iter().zip(batch_r) {
            l_base += out_coords[pos] * l_strides[lb];
            r_base += out_coords[pos] * r_strides[rb];
            pos += 1;
        }
        for &ln in non_l {
            l_base += out_coords[pos] * l_strides[ln];
            pos += 1;
        }
        for &rn in non_r {
            r_base += out_coords[pos] * r_strides[rn];
            pos += 1;
        }

        let mut acc: Option<ElemScalar> = None;
        for k_linear in 0..contract_total {
            let mut krem = k_linear;
            for d in (0..contract_l.len()).rev() {
                let sz = l_dims[contract_l[d]];
                k_coords[d] = krem % sz;
                krem /= sz;
            }
            let mut l_idx = l_base;
            let mut r_idx = r_base;
            for (k_i, (&lc, &rc)) in contract_l.iter().zip(contract_r).enumerate() {
                l_idx += k_coords[k_i] * l_strides[lc];
                r_idx += k_coords[k_i] * r_strides[rc];
            }
            let prod = scalar_mul(
                read_elem_scalar(lhs, l_idx, dtype)?,
                read_elem_scalar(rhs, r_idx, dtype)?,
            );
            acc = Some(match acc {
                None => prod,
                Some(prev) => scalar_reduce(ReduceKind::Add, prev, prod),
            });
        }
        if let Some(res) = acc {
            write_elem_scalar(out, linear, res);
        }
    }
    Ok(())
}
