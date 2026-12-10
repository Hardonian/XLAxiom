// SPDX-License-Identifier: Apache-2.0

//! Static compute (FLOPs), peak live memory, and OpenXLA Shardy ICI communication cost estimator.

use std::collections::{BTreeMap, BTreeSet};

use xlaxiom_core::CoreError;

use crate::error::IrError;
use crate::ir::{Module, OpKind, SdyMesh, TensorSharding, TensorType, ValueId};
use crate::verify::verify_module;

/// Static compute, peak memory footprint, and Shardy ICI communication report for a [`Module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleCostReport {
    /// Number of SSA operations in `module.ops`.
    pub op_count: usize,
    /// Total floating-point/element arithmetic operations across all ops.
    pub total_flops: u64,
    /// Peak simultaneously live tensor bytes across module inputs and sequential op execution.
    pub peak_live_bytes: u64,
    /// Estimated per-device Shardy ICI collective communication volume in bytes.
    pub collective_ici_bytes: u64,
    /// Number of `sdy.reshard` operations.
    pub reshard_count: usize,
    /// Number of `sdy.all_reduce` operations.
    pub all_reduce_count: usize,
    /// Number of `sdy.all_gather` operations.
    pub all_gather_count: usize,
    /// Number of `sdy.reduce_scatter` operations.
    pub reduce_scatter_count: usize,
}

fn usize_to_u64(value: usize) -> Result<u64, IrError> {
    u64::try_from(value).map_err(|_| IrError::Core(CoreError::ShapeOverflow))
}

fn tensor_elements_u64(ty: &TensorType) -> Result<u64, IrError> {
    usize_to_u64(ty.shape.checked_num_elements()?)
}

fn tensor_bytes_u64(ty: &TensorType) -> Result<u64, IrError> {
    usize_to_u64(ty.shape.checked_byte_len(ty.dtype)?)
}

fn shard_bytes_for(
    ty: &TensorType,
    sharding: Option<&TensorSharding>,
    meshes: &BTreeMap<&str, &SdyMesh>,
) -> Result<u64, IrError> {
    match sharding {
        Some(sh) => {
            let mesh = meshes
                .get(sh.mesh_name.as_str())
                .copied()
                .ok_or_else(|| IrError::UnknownMesh(sh.mesh_name.clone()))?;
            let local_shape = sh.local_shape(&ty.shape, mesh)?;
            usize_to_u64(local_shape.checked_byte_len(ty.dtype)?)
        }
        None => tensor_bytes_u64(ty),
    }
}

fn axes_ring_size(mesh: &SdyMesh, axes: &[String]) -> Result<u64, IrError> {
    let _ = mesh.total_devices()?;
    let mut ring_size: u64 = 1;
    for ax in axes {
        let ax_size = mesh.axis_size(ax).ok_or_else(|| IrError::UnknownMeshAxis {
            mesh: mesh.name.clone(),
            axis: ax.clone(),
        })?;
        ring_size = ring_size
            .checked_mul(usize_to_u64(ax_size)?)
            .ok_or_else(|| IrError::MeshOverflow(mesh.name.clone()))?;
    }
    Ok(ring_size)
}

fn estimate_op_flops(
    op: &OpKind,
    out_ty: &TensorType,
    types: &BTreeMap<ValueId, &TensorType>,
) -> Result<u64, IrError> {
    match op {
        OpKind::Constant { .. }
        | OpKind::BroadcastInDim { .. }
        | OpKind::Reshape { .. }
        | OpKind::Transpose { .. }
        | OpKind::Convert { .. }
        | OpKind::SdyShardingConstraint { .. }
        | OpKind::SdyReshard { .. }
        | OpKind::SdyAllGather { .. } => Ok(0),

        OpKind::Abs { .. }
        | OpKind::Negate { .. }
        | OpKind::Sqrt { .. }
        | OpKind::Exponential { .. }
        | OpKind::Log { .. }
        | OpKind::Sine { .. }
        | OpKind::Cosine { .. }
        | OpKind::Tanh { .. }
        | OpKind::Add { .. }
        | OpKind::Subtract { .. }
        | OpKind::Multiply { .. }
        | OpKind::Divide { .. }
        | OpKind::Maximum { .. }
        | OpKind::Minimum { .. } => tensor_elements_u64(out_ty),

        OpKind::DotGeneral {
            lhs,
            lhs_contracting_dims,
            ..
        } => {
            let output_elements = tensor_elements_u64(out_ty)?;
            let lhs_dims = types[lhs].dims();
            let mut contracting_product: u64 = 1;
            for &lc in lhs_contracting_dims {
                contracting_product = contracting_product
                    .checked_mul(usize_to_u64(lhs_dims[lc])?)
                    .ok_or(IrError::Core(CoreError::ShapeOverflow))?;
            }
            2u64.checked_mul(output_elements)
                .and_then(|v| v.checked_mul(contracting_product))
                .ok_or(IrError::Core(CoreError::ShapeOverflow))
        }

        OpKind::Reduce { input, .. }
        | OpKind::SdyAllReduce { input, .. }
        | OpKind::SdyReduceScatter { input, .. } => tensor_elements_u64(types[input]),
    }
}

/// Estimates compute FLOPs, exact topological peak live bytes, and Shardy ICI collective bytes
/// for a verified StableHLO + OpenXLA Shardy [`Module`].
pub fn estimate_module_cost(module: &Module) -> Result<ModuleCostReport, IrError> {
    verify_module(module)?;

    let mut meshes: BTreeMap<&str, &SdyMesh> = BTreeMap::new();
    for mesh in &module.meshes {
        let _ = mesh.total_devices()?;
        meshes.insert(mesh.name.as_str(), mesh);
    }

    let mut types: BTreeMap<ValueId, &TensorType> = BTreeMap::new();
    let mut shardings: BTreeMap<ValueId, Option<&TensorSharding>> = BTreeMap::new();
    let mut bytes_of: BTreeMap<ValueId, u64> = BTreeMap::new();

    for arg in &module.inputs {
        types.insert(arg.id, &arg.ty);
        shardings.insert(arg.id, arg.sharding.as_ref());
        bytes_of.insert(arg.id, tensor_bytes_u64(&arg.ty)?);
    }
    for op in &module.ops {
        types.insert(op.result, &op.ty);
        shardings.insert(op.result, op.sharding.as_ref());
        bytes_of.insert(op.result, tensor_bytes_u64(&op.ty)?);
    }

    // Track each ValueId's last consumer operation index (usize::MAX if returned by @main).
    let mut last_use: BTreeMap<ValueId, usize> = BTreeMap::new();
    for (idx, op) in module.ops.iter().enumerate() {
        for operand in op.op.operands() {
            last_use.insert(operand, idx);
        }
    }
    for &out_id in &module.outputs {
        last_use.insert(out_id, usize::MAX);
    }

    let mut live: BTreeSet<ValueId> = BTreeSet::new();
    let mut live_bytes: u64 = 0;
    for arg in &module.inputs {
        if live.insert(arg.id) {
            live_bytes = live_bytes
                .checked_add(bytes_of[&arg.id])
                .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
        }
    }
    let mut peak_live_bytes = live_bytes;

    // Unused inputs exist at function entry snapshot, then do not occupy op working memory.
    for arg in &module.inputs {
        if !last_use.contains_key(&arg.id) && live.remove(&arg.id) {
            live_bytes = live_bytes
                .checked_sub(bytes_of[&arg.id])
                .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
        }
    }

    let mut total_flops: u64 = 0;
    let mut collective_ici_bytes: u64 = 0;
    let mut reshard_count: usize = 0;
    let mut all_reduce_count: usize = 0;
    let mut all_gather_count: usize = 0;
    let mut reduce_scatter_count: usize = 0;

    for (idx, op) in module.ops.iter().enumerate() {
        let op_flops = estimate_op_flops(&op.op, &op.ty, &types)?;
        total_flops = total_flops
            .checked_add(op_flops)
            .ok_or(IrError::Core(CoreError::ShapeOverflow))?;

        match &op.op {
            OpKind::SdyReshard { input, sharding } => {
                reshard_count += 1;
                let in_sharding = shardings.get(input).copied().flatten();
                if in_sharding != Some(sharding) {
                    let out_shard_bytes = shard_bytes_for(&op.ty, Some(sharding), &meshes)?;
                    collective_ici_bytes = collective_ici_bytes
                        .checked_add(out_shard_bytes)
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                }
            }
            OpKind::SdyAllReduce { axes, .. } => {
                all_reduce_count += 1;
                let out_s = op
                    .sharding
                    .as_ref()
                    .ok_or_else(|| IrError::InvalidShardyOp {
                        reason: "sdy.all_reduce requires output TensorSharding".to_string(),
                    })?;
                let mesh = meshes
                    .get(out_s.mesh_name.as_str())
                    .copied()
                    .ok_or_else(|| IrError::UnknownMesh(out_s.mesh_name.clone()))?;
                let ring_size = axes_ring_size(mesh, axes)?;
                let shard_bytes = shard_bytes_for(&op.ty, Some(out_s), &meshes)?;
                if ring_size > 1 {
                    let ici_bytes = 2u64
                        .checked_mul(ring_size - 1)
                        .and_then(|v| v.checked_mul(shard_bytes))
                        .and_then(|v| v.checked_div(ring_size))
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                    collective_ici_bytes = collective_ici_bytes
                        .checked_add(ici_bytes)
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                }
            }
            OpKind::SdyAllGather { input, axes, .. } => {
                all_gather_count += 1;
                let in_s = shardings.get(input).copied().flatten().ok_or_else(|| {
                    IrError::InvalidShardyOp {
                        reason: "sdy.all_gather requires input TensorSharding".to_string(),
                    }
                })?;
                let mesh = meshes
                    .get(in_s.mesh_name.as_str())
                    .copied()
                    .ok_or_else(|| IrError::UnknownMesh(in_s.mesh_name.clone()))?;
                let ring_size = axes_ring_size(mesh, axes)?;
                let in_shard_bytes = shard_bytes_for(types[input], Some(in_s), &meshes)?;
                if ring_size > 1 {
                    let ici_bytes = in_shard_bytes
                        .checked_mul(ring_size - 1)
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                    collective_ici_bytes = collective_ici_bytes
                        .checked_add(ici_bytes)
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                }
            }
            OpKind::SdyReduceScatter { axes, .. } => {
                reduce_scatter_count += 1;
                let out_s = op
                    .sharding
                    .as_ref()
                    .ok_or_else(|| IrError::InvalidShardyOp {
                        reason: "sdy.reduce_scatter requires output TensorSharding".to_string(),
                    })?;
                let mesh = meshes
                    .get(out_s.mesh_name.as_str())
                    .copied()
                    .ok_or_else(|| IrError::UnknownMesh(out_s.mesh_name.clone()))?;
                let ring_size = axes_ring_size(mesh, axes)?;
                let out_shard_bytes = shard_bytes_for(&op.ty, Some(out_s), &meshes)?;
                if ring_size > 1 {
                    let ici_bytes = out_shard_bytes
                        .checked_mul(ring_size - 1)
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                    collective_ici_bytes = collective_ici_bytes
                        .checked_add(ici_bytes)
                        .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
                }
            }
            _ => {}
        }

        if live.insert(op.result) {
            live_bytes = live_bytes
                .checked_add(bytes_of[&op.result])
                .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
        }
        peak_live_bytes = peak_live_bytes.max(live_bytes);

        for operand in op.op.operands() {
            if last_use.get(&operand).copied().unwrap_or(0) <= idx && live.remove(&operand) {
                live_bytes = live_bytes
                    .checked_sub(bytes_of[&operand])
                    .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
            }
        }
        if !last_use.contains_key(&op.result) && live.remove(&op.result) {
            live_bytes = live_bytes
                .checked_sub(bytes_of[&op.result])
                .ok_or(IrError::Core(CoreError::ByteLengthOverflow))?;
        }
    }

    Ok(ModuleCostReport {
        op_count: module.ops.len(),
        total_flops,
        peak_live_bytes,
        collective_ici_bytes,
        reshard_count,
        all_reduce_count,
        all_gather_count,
        reduce_scatter_count,
    })
}

#[cfg(test)]
mod tests {
    use xlaxiom_core::DType;

    use super::{estimate_module_cost, ModuleCostReport};
    use crate::ir::{
        DimSharding, LiteralData, MeshAxis, ModuleBuilder, OpKind, ReduceKind, SdyMesh,
        TensorSharding, TensorType,
    };
    use crate::passes::{
        run_passes, CommonSubexpressionEliminationPass, CompilerPass, DeadCodeEliminationPass,
        Ieee754SafeAlgebraicSimplifyPass,
    };

    #[test]
    fn dot_general_rank2_and_batched_compute_exact_flops_and_peak_memory() {
        let mut builder = ModuleBuilder::new("dot_cost");
        let lhs = builder.add_input(TensorType::from_dims(vec![4, 8], DType::F32).unwrap(), None);
        let rhs = builder.add_input(
            TensorType::from_dims(vec![8, 16], DType::F32).unwrap(),
            None,
        );
        let out = builder.add_op(
            OpKind::DotGeneral {
                lhs,
                rhs,
                lhs_batching_dims: vec![],
                rhs_batching_dims: vec![],
                lhs_contracting_dims: vec![1],
                rhs_contracting_dims: vec![0],
            },
            TensorType::from_dims(vec![4, 16], DType::F32).unwrap(),
            None,
        );
        let module = builder.finish(vec![out]);

        let report = estimate_module_cost(&module).unwrap();
        assert_eq!(
            report,
            ModuleCostReport {
                op_count: 1,
                total_flops: 1024,
                peak_live_bytes: (4 * 8 + 8 * 16 + 4 * 16) * 4,
                collective_ici_bytes: 0,
                reshard_count: 0,
                all_reduce_count: 0,
                all_gather_count: 0,
                reduce_scatter_count: 0,
            }
        );

        let mut b2 = ModuleBuilder::new("batched_dot_cost");
        let bl = b2.add_input(
            TensorType::from_dims(vec![2, 4, 8], DType::F32).unwrap(),
            None,
        );
        let br = b2.add_input(
            TensorType::from_dims(vec![2, 8, 16], DType::F32).unwrap(),
            None,
        );
        let bo = b2.add_op(
            OpKind::DotGeneral {
                lhs: bl,
                rhs: br,
                lhs_batching_dims: vec![0],
                rhs_batching_dims: vec![0],
                lhs_contracting_dims: vec![2],
                rhs_contracting_dims: vec![1],
            },
            TensorType::from_dims(vec![2, 4, 16], DType::F32).unwrap(),
            None,
        );
        let m2 = b2.finish(vec![bo]);
        assert_eq!(estimate_module_cost(&m2).unwrap().total_flops, 2048);
    }

    #[test]
    fn shardy_all_reduce_4chip_mesh_reports_exact_ring_ici_bytes() {
        let mut builder = ModuleBuilder::new("all_reduce_4chip");
        builder.add_mesh(SdyMesh::new("mesh", vec![MeshAxis::new("x", 4)]));

        let ty = TensorType::from_dims(vec![8, 16], DType::F32).unwrap();
        let shard_bytes: u64 = 8 * 16 * 4; // 512 bytes replicated across x=4 partial shards
        let in_sharding =
            TensorSharding::replicated("mesh", 2).with_unreduced_axes(vec!["x".to_string()]);
        let out_sharding = TensorSharding::replicated("mesh", 2);

        let x = builder.add_input(ty.clone(), Some(in_sharding));
        let ar = builder.add_op(
            OpKind::SdyAllReduce {
                input: x,
                axes: vec!["x".to_string()],
                kind: ReduceKind::Add,
            },
            ty,
            Some(out_sharding),
        );
        let module = builder.finish(vec![ar]);

        let report = estimate_module_cost(&module).unwrap();
        assert_eq!(report.all_reduce_count, 1);
        assert_eq!(report.collective_ici_bytes, 2 * 3 * shard_bytes / 4);
        assert_eq!(report.total_flops, 8 * 16);
    }

    #[test]
    fn shardy_2d_all_gather_reduce_scatter_and_reshard_ici_bytes() {
        let mut builder = ModuleBuilder::new("shardy_collectives");
        builder.add_mesh(SdyMesh::new(
            "mesh",
            vec![MeshAxis::new("x", 2), MeshAxis::new("y", 4)],
        ));
        let ty = TensorType::from_dims(vec![8, 16], DType::F32).unwrap();
        // Global bytes = 512. Sharded on ("x", "y") => 8x total shards => local shard = 64 bytes.
        let s_xy = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::closed(vec!["y".to_string()]),
            ],
        );
        // Gather "y" => sharded on ("x", {}) => local shard = 256 bytes.
        let s_x = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::replicated(),
            ],
        );
        // Reshard to ({}, "y") => local shard = 128 bytes.
        let s_y = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::replicated(),
                DimSharding::closed(vec!["y".to_string()]),
            ],
        );

        let inp = builder.add_input(ty.clone(), Some(s_xy));
        let gathered = builder.add_op(
            OpKind::SdyAllGather {
                input: inp,
                gather_dim: 1,
                axes: vec!["y".to_string()],
            },
            ty.clone(),
            Some(s_x.clone()),
        );
        let resharded = builder.add_op(
            OpKind::SdyReshard {
                input: gathered,
                sharding: s_y.clone(),
            },
            ty.clone(),
            Some(s_y),
        );
        let rs = builder.add_op(
            OpKind::SdyReduceScatter {
                input: resharded,
                scatter_dim: 0,
                axes: vec!["x".to_string()],
                kind: ReduceKind::Add,
            },
            ty,
            Some(TensorSharding::new(
                "mesh",
                vec![
                    DimSharding::closed(vec!["x".to_string()]),
                    DimSharding::closed(vec!["y".to_string()]),
                ],
            )),
        );
        let module = builder.finish(vec![rs]);

        let report = estimate_module_cost(&module).unwrap();
        assert_eq!(report.all_gather_count, 1);
        assert_eq!(report.reshard_count, 1);
        assert_eq!(report.reduce_scatter_count, 1);
        // AllGather: (4 - 1) * 64 = 192 bytes
        // Reshard: output shard ({}, "y") = 512 / 4 = 128 bytes
        // ReduceScatter: output shard ("x", "y") = 64 bytes, (2 - 1) * 64 = 64 bytes
        assert_eq!(report.collective_ici_bytes, 192 + 128 + 64);
        // AllGather = 0 FLOPs, Reshard = 0 FLOPs, ReduceScatter = input_elements (128) FLOPs
        assert_eq!(report.total_flops, 128);
    }

    #[test]
    fn passes_monotonically_reduce_flops_and_peak_live_bytes_on_redundant_graph() {
        let mut builder = ModuleBuilder::new("redundant_graph");
        let ty = TensorType::from_dims(vec![16, 16], DType::F32).unwrap();
        let x = builder.add_input(ty.clone(), None);
        let y = builder.add_input(ty.clone(), None);

        let ones = builder.add_op(
            OpKind::Constant {
                value: LiteralData::from_f32_slice(&[1.0; 256]),
            },
            ty.clone(),
            None,
        );
        // Algebraic simplify eliminates x * 1.0 -> x
        let x_id = builder.add_op(OpKind::Multiply { lhs: x, rhs: ones }, ty.clone(), None);
        // Duplicate expressions eliminated by CSE
        let sum_a = builder.add_op(OpKind::Add { lhs: x_id, rhs: y }, ty.clone(), None);
        let sum_b = builder.add_op(OpKind::Add { lhs: x, rhs: y }, ty.clone(), None);
        let prod = builder.add_op(
            OpKind::Multiply {
                lhs: sum_a,
                rhs: sum_b,
            },
            ty.clone(),
            None,
        );
        // Dead chain eliminated by DCE
        let dead_t = builder.add_op(OpKind::Negate { input: prod }, ty.clone(), None);
        let _dead_u = builder.add_op(OpKind::Abs { input: dead_t }, ty, None);

        let initial = builder.finish(vec![prod]);
        let c0 = estimate_module_cost(&initial).unwrap();

        let alg = Ieee754SafeAlgebraicSimplifyPass::new();
        let cse = CommonSubexpressionEliminationPass::new();
        let dce = DeadCodeEliminationPass::new();

        let after_alg = run_passes(&initial, &[&alg as &dyn CompilerPass]).unwrap();
        let c1 = estimate_module_cost(&after_alg).unwrap();

        let after_cse = run_passes(&after_alg, &[&cse as &dyn CompilerPass]).unwrap();
        let c2 = estimate_module_cost(&after_cse).unwrap();

        let after_dce = run_passes(&after_cse, &[&dce as &dyn CompilerPass]).unwrap();
        let c3 = estimate_module_cost(&after_dce).unwrap();

        assert!(c1.total_flops <= c0.total_flops && c1.peak_live_bytes <= c0.peak_live_bytes);
        assert!(c2.total_flops <= c1.total_flops && c2.peak_live_bytes <= c1.peak_live_bytes);
        assert!(c3.total_flops <= c2.total_flops && c3.peak_live_bytes <= c2.peak_live_bytes);
        assert!(c3.total_flops < c0.total_flops);
        assert!(c3.peak_live_bytes < c0.peak_live_bytes);
        assert_eq!(c3.op_count, 2); // add(x, y) and mul(sum, sum)
    }

    #[test]
    fn data_movement_ops_report_zero_flops_and_invalid_ir_is_rejected() {
        let mut builder = ModuleBuilder::new("movement_only");
        let x = builder.add_input(TensorType::from_dims(vec![2, 3], DType::F32).unwrap(), None);
        let t = builder.add_op(
            OpKind::Transpose {
                input: x,
                permutation: vec![1, 0],
            },
            TensorType::from_dims(vec![3, 2], DType::F32).unwrap(),
            None,
        );
        let r = builder.add_op(
            OpKind::Reshape { input: t },
            TensorType::from_dims(vec![6], DType::F32).unwrap(),
            None,
        );
        let c = builder.add_op(
            OpKind::Convert { input: r },
            TensorType::from_dims(vec![6], DType::F64).unwrap(),
            None,
        );
        let mut module = builder.finish(vec![c]);
        let report = estimate_module_cost(&module).unwrap();
        assert_eq!(report.total_flops, 0);
        // At convert step: r (24B) + c (48B) = 72B; at transpose step: x (24B) + t (24B) = 48B
        assert_eq!(report.peak_live_bytes, 72);

        module.outputs.clear();
        assert!(estimate_module_cost(&module).is_err());
    }
}
