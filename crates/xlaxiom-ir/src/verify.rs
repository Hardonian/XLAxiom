// SPDX-License-Identifier: Apache-2.0

//! Static SSA, shape, dtype, and OpenXLA Shardy verifier for [`Module`].

use std::collections::{BTreeMap, BTreeSet};

use xlaxiom_core::{DType, Shape};

use crate::error::IrError;
use crate::ir::{LiteralData, Module, OpKind, SdyMesh, TensorSharding, TensorType, ValueId};

/// Verifies every static invariant of `module`:
/// - Valid identifiers and unique Shardy meshes/axes.
/// - SSA value uniqueness and strict dominance (topological def-before-use).
/// - Shape/dtype inference and overflow-checked element counts.
/// - `transpose` permutation bijection, `dot_general` rank/contracting match,
///   `reshape` element conservation, `broadcast_in_dim` monotonicity, and `reduce` axes.
/// - OpenXLA Shardy mesh existence, rank alignment, axis exclusivity, and dimension divisibility.
pub fn verify_module(module: &Module) -> Result<(), IrError> {
    if !is_valid_symbol(&module.name) {
        return Err(IrError::InvalidIdentifier {
            kind: "module",
            name: module.name.clone(),
        });
    }

    let mut meshes: BTreeMap<&str, &SdyMesh> = BTreeMap::new();
    for mesh in &module.meshes {
        if !is_valid_symbol(&mesh.name) {
            return Err(IrError::InvalidIdentifier {
                kind: "mesh",
                name: mesh.name.clone(),
            });
        }
        if meshes.insert(mesh.name.as_str(), mesh).is_some() {
            return Err(IrError::DuplicateMeshName(mesh.name.clone()));
        }
        if mesh.axes.is_empty() {
            return Err(IrError::EmptyMesh(mesh.name.clone()));
        }
        let mut axis_names = BTreeSet::new();
        for ax in &mesh.axes {
            if !is_valid_axis_name(&ax.name) {
                return Err(IrError::InvalidIdentifier {
                    kind: "axis",
                    name: ax.name.clone(),
                });
            }
            if !axis_names.insert(ax.name.as_str()) {
                return Err(IrError::DuplicateMeshAxis {
                    mesh: mesh.name.clone(),
                    axis: ax.name.clone(),
                });
            }
        }
        let _ = mesh.total_devices()?;
    }

    let mut defined: BTreeMap<ValueId, (&TensorType, Option<&TensorSharding>)> = BTreeMap::new();
    for arg in &module.inputs {
        let _ = arg.ty.shape.checked_num_elements()?;
        if let Some(sharding) = &arg.sharding {
            verify_tensor_sharding(sharding, &arg.ty.shape, &meshes)?;
        }
        if defined
            .insert(arg.id, (&arg.ty, arg.sharding.as_ref()))
            .is_some()
        {
            return Err(IrError::DuplicateValueId(arg.id));
        }
    }

    let mut all_op_results = BTreeSet::new();
    for op in &module.ops {
        if defined.contains_key(&op.result) || !all_op_results.insert(op.result) {
            return Err(IrError::DuplicateValueId(op.result));
        }
    }

    for op in &module.ops {
        for operand in op.op.operands() {
            if !defined.contains_key(&operand) {
                if all_op_results.contains(&operand) {
                    return Err(IrError::NonDominatedUse {
                        op_result: op.result,
                        operand,
                    });
                }
                return Err(IrError::UndefinedValueId(operand));
            }
        }

        let _ = op.ty.shape.checked_num_elements()?;
        if let Some(sharding) = &op.sharding {
            verify_tensor_sharding(sharding, &op.ty.shape, &meshes)?;
        }

        verify_operation(&op.op, &op.ty, op.sharding.as_ref(), &defined, &meshes)?;

        defined.insert(op.result, (&op.ty, op.sharding.as_ref()));
    }

    if module.outputs.is_empty() {
        return Err(IrError::EmptyOutputs);
    }
    for &out_id in &module.outputs {
        if !defined.contains_key(&out_id) {
            return Err(IrError::UndefinedValueId(out_id));
        }
    }

    Ok(())
}

/// Validates a [`TensorSharding`] against `shape` and declared `meshes`.
pub fn verify_tensor_sharding(
    sharding: &TensorSharding,
    shape: &Shape,
    meshes: &BTreeMap<&str, &SdyMesh>,
) -> Result<(), IrError> {
    let mesh = meshes
        .get(sharding.mesh_name.as_str())
        .copied()
        .ok_or_else(|| IrError::UnknownMesh(sharding.mesh_name.clone()))?;

    // Also called directly, without verify_module's mesh preflight.
    if mesh.axes.is_empty() {
        return Err(IrError::EmptyMesh(mesh.name.clone()));
    }
    mesh.total_devices()?;
    if sharding.dim_shardings.len() != shape.rank() {
        return Err(IrError::ShardingRankMismatch {
            expected: shape.rank(),
            actual: sharding.dim_shardings.len(),
        });
    }

    let mut seen_axes = BTreeSet::new();
    for (dim_idx, (&dim_size, dim_sharding)) in
        shape.dims().iter().zip(&sharding.dim_shardings).enumerate()
    {
        let mut factor = 1usize;
        for ax in &dim_sharding.axes {
            let ax_size = mesh.axis_size(ax).ok_or_else(|| IrError::UnknownMeshAxis {
                mesh: mesh.name.clone(),
                axis: ax.clone(),
            })?;
            if !seen_axes.insert(ax.as_str()) {
                return Err(IrError::DuplicateAxisInSharding {
                    mesh: mesh.name.clone(),
                    axis: ax.clone(),
                });
            }
            factor = factor
                .checked_mul(ax_size)
                .ok_or_else(|| IrError::MeshOverflow(mesh.name.clone()))?;
        }
        if dim_size % factor != 0 {
            return Err(IrError::DimensionNotDivisible {
                dim: dim_idx,
                size: dim_size,
                factor,
            });
        }
    }

    for ax in &sharding.replicated_axes {
        if mesh.axis_size(ax).is_none() {
            return Err(IrError::UnknownMeshAxis {
                mesh: mesh.name.clone(),
                axis: ax.clone(),
            });
        }
        if !seen_axes.insert(ax.as_str()) {
            return Err(IrError::DuplicateAxisInSharding {
                mesh: mesh.name.clone(),
                axis: ax.clone(),
            });
        }
    }

    for ax in &sharding.unreduced_axes {
        if mesh.axis_size(ax).is_none() {
            return Err(IrError::UnknownMeshAxis {
                mesh: mesh.name.clone(),
                axis: ax.clone(),
            });
        }
        if !seen_axes.insert(ax.as_str()) {
            return Err(IrError::DuplicateAxisInSharding {
                mesh: mesh.name.clone(),
                axis: ax.clone(),
            });
        }
    }

    Ok(())
}

fn verify_operation(
    op: &OpKind,
    out_ty: &TensorType,
    out_sharding: Option<&TensorSharding>,
    defined: &BTreeMap<ValueId, (&TensorType, Option<&TensorSharding>)>,
    meshes: &BTreeMap<&str, &SdyMesh>,
) -> Result<(), IrError> {
    match op {
        OpKind::Constant { value } => {
            if value.dtype() != out_ty.dtype {
                return Err(IrError::LiteralDTypeMismatch {
                    expected: out_ty.dtype,
                    actual: value.dtype(),
                });
            }
            let expected = out_ty.shape.checked_num_elements()?;
            if value.len() != expected {
                return Err(IrError::LiteralCountMismatch {
                    expected,
                    actual: value.len(),
                });
            }
            if let LiteralData::Bool(bytes) = value {
                for &b in bytes {
                    if b > 1 {
                        return Err(IrError::InvalidBoolLiteral(b));
                    }
                }
            }
            Ok(())
        }
        OpKind::Abs { input } | OpKind::Negate { input } => {
            let (in_ty, _) = defined[input];
            require_numeric(op.mnemonic(), in_ty.dtype)?;
            require_same_type(op.mnemonic(), in_ty, out_ty)
        }
        OpKind::Sqrt { input }
        | OpKind::Exponential { input }
        | OpKind::Log { input }
        | OpKind::Sine { input }
        | OpKind::Cosine { input }
        | OpKind::Tanh { input } => {
            let (in_ty, _) = defined[input];
            if !in_ty.dtype.is_float() {
                return Err(IrError::UnsupportedDType {
                    op: op.mnemonic(),
                    dtype: in_ty.dtype,
                });
            }
            require_same_type(op.mnemonic(), in_ty, out_ty)
        }
        OpKind::Convert { input } => {
            let (in_ty, _) = defined[input];
            if in_ty.shape != out_ty.shape {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.convert",
                    expected: format!("{}", in_ty.shape),
                    actual: format!("{}", out_ty.shape),
                });
            }
            Ok(())
        }
        OpKind::Add { lhs, rhs }
        | OpKind::Subtract { lhs, rhs }
        | OpKind::Multiply { lhs, rhs }
        | OpKind::Divide { lhs, rhs }
        | OpKind::Maximum { lhs, rhs }
        | OpKind::Minimum { lhs, rhs } => {
            let (lhs_ty, _) = defined[lhs];
            let (rhs_ty, _) = defined[rhs];
            require_numeric(op.mnemonic(), lhs_ty.dtype)?;
            require_same_type(op.mnemonic(), lhs_ty, rhs_ty)?;
            require_same_type(op.mnemonic(), lhs_ty, out_ty)
        }
        OpKind::BroadcastInDim {
            input,
            broadcast_dimensions,
        } => {
            let (in_ty, _) = defined[input];
            if in_ty.dtype != out_ty.dtype {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.broadcast_in_dim dtype",
                    expected: in_ty.dtype.to_string(),
                    actual: out_ty.dtype.to_string(),
                });
            }
            if broadcast_dimensions.len() != in_ty.rank() {
                return Err(IrError::InvalidBroadcast {
                    reason: format!(
                        "broadcast_dimensions len {} does not match input rank {}",
                        broadcast_dimensions.len(),
                        in_ty.rank()
                    ),
                });
            }
            let out_dims = out_ty.dims();
            let in_dims = in_ty.dims();
            let mut prev: Option<usize> = None;
            for (in_ax, &out_ax) in broadcast_dimensions.iter().enumerate() {
                if out_ax >= out_dims.len() {
                    return Err(IrError::InvalidBroadcast {
                        reason: format!(
                            "broadcast dimension {out_ax} out of bounds for output rank {}",
                            out_dims.len()
                        ),
                    });
                }
                if let Some(p) = prev {
                    if out_ax <= p {
                        return Err(IrError::InvalidBroadcast {
                            reason: format!(
                                "broadcast_dimensions must be strictly increasing, got {broadcast_dimensions:?}"
                            ),
                        });
                    }
                }
                prev = Some(out_ax);
                if in_dims[in_ax] != out_dims[out_ax] && in_dims[in_ax] != 1 {
                    return Err(IrError::InvalidBroadcast {
                        reason: format!(
                            "input dim {in_ax} (size {}) cannot broadcast to output dim {out_ax} (size {})",
                            in_dims[in_ax], out_dims[out_ax]
                        ),
                    });
                }
            }
            Ok(())
        }
        OpKind::Reshape { input } => {
            let (in_ty, _) = defined[input];
            if in_ty.dtype != out_ty.dtype {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.reshape dtype",
                    expected: in_ty.dtype.to_string(),
                    actual: out_ty.dtype.to_string(),
                });
            }
            let in_elems = in_ty.shape.checked_num_elements()?;
            let out_elems = out_ty.shape.checked_num_elements()?;
            if in_elems != out_elems {
                return Err(IrError::InvalidReshape {
                    input_elements: in_elems,
                    output_elements: out_elems,
                });
            }
            Ok(())
        }
        OpKind::Transpose { input, permutation } => {
            let (in_ty, _) = defined[input];
            if in_ty.dtype != out_ty.dtype {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.transpose dtype",
                    expected: in_ty.dtype.to_string(),
                    actual: out_ty.dtype.to_string(),
                });
            }
            let rank = in_ty.rank();
            if permutation.len() != rank {
                return Err(IrError::InvalidTranspose {
                    rank,
                    permutation: permutation.clone(),
                });
            }
            let mut seen = vec![false; rank];
            for &ax in permutation {
                if ax >= rank || seen[ax] {
                    return Err(IrError::InvalidTranspose {
                        rank,
                        permutation: permutation.clone(),
                    });
                }
                seen[ax] = true;
            }
            let expected_dims: Vec<usize> =
                permutation.iter().map(|&ax| in_ty.dims()[ax]).collect();
            if out_ty.dims() != expected_dims.as_slice() {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.transpose shape",
                    expected: format!("{expected_dims:?}"),
                    actual: format!("{:?}", out_ty.dims()),
                });
            }
            Ok(())
        }
        OpKind::DotGeneral {
            lhs,
            rhs,
            lhs_batching_dims,
            rhs_batching_dims,
            lhs_contracting_dims,
            rhs_contracting_dims,
        } => verify_dot_general(
            defined[lhs].0,
            defined[rhs].0,
            out_ty,
            lhs_batching_dims,
            rhs_batching_dims,
            lhs_contracting_dims,
            rhs_contracting_dims,
        ),
        OpKind::Reduce {
            input, dimensions, ..
        } => {
            let (in_ty, _) = defined[input];
            require_numeric("stablehlo.reduce", in_ty.dtype)?;
            if in_ty.dtype != out_ty.dtype {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.reduce dtype",
                    expected: in_ty.dtype.to_string(),
                    actual: out_ty.dtype.to_string(),
                });
            }
            let rank = in_ty.rank();
            let mut reduced = vec![false; rank];
            for &d in dimensions {
                if d >= rank {
                    return Err(IrError::InvalidReduction {
                        reason: format!("reduction dim {d} out of bounds for rank {rank}"),
                    });
                }
                if reduced[d] {
                    return Err(IrError::InvalidReduction {
                        reason: format!("duplicate reduction dim {d}"),
                    });
                }
                reduced[d] = true;
            }
            let expected_dims: Vec<usize> = in_ty
                .dims()
                .iter()
                .enumerate()
                .filter_map(|(idx, &dim)| (!reduced[idx]).then_some(dim))
                .collect();
            if out_ty.dims() != expected_dims.as_slice() {
                return Err(IrError::TypeMismatch {
                    context: "stablehlo.reduce shape",
                    expected: format!("{expected_dims:?}"),
                    actual: format!("{:?}", out_ty.dims()),
                });
            }
            Ok(())
        }
        OpKind::SdyShardingConstraint { input, sharding } => {
            let (in_ty, in_sharding) = defined[input];
            require_same_type("sdy.sharding_constraint", in_ty, out_ty)?;
            verify_tensor_sharding(sharding, &out_ty.shape, meshes)?;
            if out_sharding != Some(sharding) {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.sharding_constraint op.sharding must match target sharding"
                        .to_string(),
                });
            }
            let expected_unreduced: &[String] =
                in_sharding.map_or(&[], |s| s.unreduced_axes.as_slice());
            if sharding.unreduced_axes.as_slice() != expected_unreduced {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.sharding_constraint cannot alter unreduced_axes".to_string(),
                });
            }
            Ok(())
        }
        OpKind::SdyReshard { input, sharding } => {
            let (in_ty, in_sharding) = defined[input];
            require_same_type("sdy.reshard", in_ty, out_ty)?;
            verify_tensor_sharding(sharding, &out_ty.shape, meshes)?;
            if out_sharding != Some(sharding) {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.reshard op.sharding must match target sharding".to_string(),
                });
            }
            let expected_unreduced: &[String] =
                in_sharding.map_or(&[], |s| s.unreduced_axes.as_slice());
            if sharding.unreduced_axes.as_slice() != expected_unreduced {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.reshard cannot alter unreduced_axes".to_string(),
                });
            }
            Ok(())
        }
        OpKind::SdyAllReduce { input, axes, .. } => {
            let (in_ty, in_sharding) = defined[input];
            require_numeric("sdy.all_reduce", in_ty.dtype)?;
            require_same_type("sdy.all_reduce", in_ty, out_ty)?;
            validate_unique_nonempty_axes("sdy.all_reduce", axes)?;
            let out_s = out_sharding.ok_or_else(|| IrError::InvalidShardyOp {
                reason: "sdy.all_reduce requires output TensorSharding".to_string(),
            })?;
            let mesh = meshes
                .get(out_s.mesh_name.as_str())
                .copied()
                .ok_or_else(|| IrError::UnknownMesh(out_s.mesh_name.clone()))?;
            let out_dim_axes = out_s.dim_axes();
            for ax in axes {
                if mesh.axis_size(ax).is_none() {
                    return Err(IrError::UnknownMeshAxis {
                        mesh: mesh.name.clone(),
                        axis: ax.clone(),
                    });
                }
                if out_dim_axes.contains(ax) || out_s.unreduced_axes.contains(ax) {
                    return Err(IrError::InvalidShardyOp {
                        reason: format!(
                            "sdy.all_reduce axis {ax:?} cannot remain in dim_shardings or unreduced_axes"
                        ),
                    });
                }
            }
            if let Some(in_s) = in_sharding {
                if in_s.mesh_name != out_s.mesh_name || in_s.dim_shardings != out_s.dim_shardings {
                    return Err(IrError::InvalidShardyOp {
                        reason: "sdy.all_reduce must preserve mesh and dim_shardings".to_string(),
                    });
                }
                let in_dim_axes = in_s.dim_axes();
                for ax in axes {
                    if in_dim_axes.contains(ax) {
                        return Err(IrError::InvalidShardyOp {
                            reason: format!(
                                "sdy.all_reduce axis {ax:?} cannot shard an input dimension"
                            ),
                        });
                    }
                }
                let expected_unreduced: Vec<String> = in_s
                    .unreduced_axes
                    .iter()
                    .filter(|ax| !axes.contains(ax))
                    .cloned()
                    .collect();
                if out_s.unreduced_axes != expected_unreduced {
                    return Err(IrError::InvalidShardyOp {
                        reason: format!(
                            "sdy.all_reduce output unreduced_axes expected {expected_unreduced:?}, got {:?}",
                            out_s.unreduced_axes
                        ),
                    });
                }
            } else if !out_s.dim_axes().is_empty() || !out_s.unreduced_axes.is_empty() {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.all_reduce on unsharded input cannot introduce dim_shardings or unreduced_axes".to_string(),
                });
            }
            Ok(())
        }
        OpKind::SdyAllGather {
            input,
            gather_dim,
            axes,
        } => {
            let (in_ty, in_sharding) = defined[input];
            require_same_type("sdy.all_gather", in_ty, out_ty)?;
            validate_unique_nonempty_axes("sdy.all_gather", axes)?;
            if *gather_dim >= out_ty.rank() {
                return Err(IrError::InvalidShardyOp {
                    reason: format!(
                        "sdy.all_gather gather_dim {gather_dim} out of bounds for rank {}",
                        out_ty.rank()
                    ),
                });
            }
            let in_s = in_sharding.ok_or_else(|| IrError::InvalidShardyOp {
                reason: "sdy.all_gather requires input TensorSharding".to_string(),
            })?;
            let out_s = out_sharding.ok_or_else(|| IrError::InvalidShardyOp {
                reason: "sdy.all_gather requires output TensorSharding".to_string(),
            })?;
            if in_s.mesh_name != out_s.mesh_name {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.all_gather mesh mismatch".to_string(),
                });
            }
            if in_s.unreduced_axes != out_s.unreduced_axes {
                return Err(IrError::InvalidShardyOp {
                    reason: "sdy.all_gather cannot alter unreduced_axes".to_string(),
                });
            }
            let in_dim_axes = &in_s.dim_shardings[*gather_dim].axes;
            if !in_dim_axes.ends_with(axes.as_slice()) {
                return Err(IrError::InvalidShardyOp {
                    reason: format!(
                        "sdy.all_gather axes {axes:?} must be a suffix of input dim {gather_dim} axes {in_dim_axes:?}"
                    ),
                });
            }
            let expected_prefix = &in_dim_axes[..in_dim_axes.len() - axes.len()];
            for d in 0..out_ty.rank() {
                if d == *gather_dim {
                    if out_s.dim_shardings[d].axes.as_slice() != expected_prefix {
                        return Err(IrError::InvalidShardyOp {
                            reason: format!(
                                "sdy.all_gather output dim {d} axes expected {expected_prefix:?}, got {:?}",
                                out_s.dim_shardings[d].axes
                            ),
                        });
                    }
                } else if out_s.dim_shardings[d] != in_s.dim_shardings[d] {
                    return Err(IrError::InvalidShardyOp {
                        reason: format!("sdy.all_gather altered non-gather dim {d}"),
                    });
                }
            }
            Ok(())
        }
        OpKind::SdyReduceScatter {
            input,
            scatter_dim,
            axes,
            ..
        } => {
            let (in_ty, in_sharding) = defined[input];
            require_numeric("sdy.reduce_scatter", in_ty.dtype)?;
            require_same_type("sdy.reduce_scatter", in_ty, out_ty)?;
            validate_unique_nonempty_axes("sdy.reduce_scatter", axes)?;
            if *scatter_dim >= out_ty.rank() {
                return Err(IrError::InvalidShardyOp {
                    reason: format!(
                        "sdy.reduce_scatter scatter_dim {scatter_dim} out of bounds for rank {}",
                        out_ty.rank()
                    ),
                });
            }
            let out_s = out_sharding.ok_or_else(|| IrError::InvalidShardyOp {
                reason: "sdy.reduce_scatter requires output TensorSharding".to_string(),
            })?;
            if !out_s.dim_shardings[*scatter_dim]
                .axes
                .ends_with(axes.as_slice())
            {
                return Err(IrError::InvalidShardyOp {
                    reason: format!(
                        "sdy.reduce_scatter output dim {scatter_dim} axes {:?} must end with {axes:?}",
                        out_s.dim_shardings[*scatter_dim].axes
                    ),
                });
            }
            let out_prefix = &out_s.dim_shardings[*scatter_dim].axes
                [..out_s.dim_shardings[*scatter_dim].axes.len() - axes.len()];
            if let Some(in_s) = in_sharding {
                if in_s.mesh_name != out_s.mesh_name {
                    return Err(IrError::InvalidShardyOp {
                        reason: "sdy.reduce_scatter mesh mismatch".to_string(),
                    });
                }
                if in_s.dim_shardings[*scatter_dim].axes.as_slice() != out_prefix {
                    return Err(IrError::InvalidShardyOp {
                        reason: "sdy.reduce_scatter input/output scatter_dim prefix mismatch"
                            .to_string(),
                    });
                }
                for d in 0..out_ty.rank() {
                    if d != *scatter_dim && in_s.dim_shardings[d] != out_s.dim_shardings[d] {
                        return Err(IrError::InvalidShardyOp {
                            reason: format!("sdy.reduce_scatter altered non-scatter dim {d}"),
                        });
                    }
                }
                let expected_unreduced: Vec<String> = in_s
                    .unreduced_axes
                    .iter()
                    .filter(|ax| !axes.contains(ax))
                    .cloned()
                    .collect();
                if out_s.unreduced_axes != expected_unreduced {
                    return Err(IrError::InvalidShardyOp {
                        reason: "sdy.reduce_scatter unreduced_axes mismatch".to_string(),
                    });
                }
            } else {
                if !out_prefix.is_empty()
                    || out_s
                        .dim_shardings
                        .iter()
                        .enumerate()
                        .any(|(d, ds)| d != *scatter_dim && !ds.axes.is_empty())
                    || !out_s.unreduced_axes.is_empty()
                {
                    return Err(IrError::InvalidShardyOp {
                        reason: "sdy.reduce_scatter on unsharded input can only shard scatter_dim by axes".to_string(),
                    });
                }
            }
            Ok(())
        }
    }
}

fn verify_dot_general(
    lhs_ty: &TensorType,
    rhs_ty: &TensorType,
    out_ty: &TensorType,
    lhs_batch: &[usize],
    rhs_batch: &[usize],
    lhs_contract: &[usize],
    rhs_contract: &[usize],
) -> Result<(), IrError> {
    require_numeric("stablehlo.dot_general", lhs_ty.dtype)?;
    if lhs_ty.dtype != rhs_ty.dtype || lhs_ty.dtype != out_ty.dtype {
        return Err(IrError::TypeMismatch {
            context: "stablehlo.dot_general dtype",
            expected: lhs_ty.dtype.to_string(),
            actual: format!("rhs={}, out={}", rhs_ty.dtype, out_ty.dtype),
        });
    }
    if lhs_ty.rank() < 2 || rhs_ty.rank() < 2 {
        return Err(IrError::InvalidDotGeneral {
            reason: format!(
                "dot_general requires rank >= 2 operands, got ranks {} and {}",
                lhs_ty.rank(),
                rhs_ty.rank()
            ),
        });
    }
    if lhs_batch.len() != rhs_batch.len() {
        return Err(IrError::InvalidDotGeneral {
            reason: format!(
                "batching_dims length mismatch: {} vs {}",
                lhs_batch.len(),
                rhs_batch.len()
            ),
        });
    }
    if lhs_contract.is_empty() || lhs_contract.len() != rhs_contract.len() {
        return Err(IrError::InvalidDotGeneral {
            reason: format!(
                "contracting_dims invalid or mismatched: {} vs {}",
                lhs_contract.len(),
                rhs_contract.len()
            ),
        });
    }

    let lhs_dims = lhs_ty.dims();
    let rhs_dims = rhs_ty.dims();

    let mut lhs_used = vec![false; lhs_ty.rank()];
    let mut rhs_used = vec![false; rhs_ty.rank()];

    let mut expected_dims = Vec::new();
    for (&lb, &rb) in lhs_batch.iter().zip(rhs_batch) {
        if lb >= lhs_ty.rank() || rb >= rhs_ty.rank() {
            return Err(IrError::InvalidDotGeneral {
                reason: format!("batching dim ({lb}, {rb}) out of bounds"),
            });
        }
        if lhs_used[lb] || rhs_used[rb] {
            return Err(IrError::InvalidDotGeneral {
                reason: "duplicate dimension index in batching_dims".to_string(),
            });
        }
        lhs_used[lb] = true;
        rhs_used[rb] = true;
        if lhs_dims[lb] != rhs_dims[rb] {
            return Err(IrError::InvalidDotGeneral {
                reason: format!(
                    "batching dimension size mismatch: {} vs {}",
                    lhs_dims[lb], rhs_dims[rb]
                ),
            });
        }
        expected_dims.push(lhs_dims[lb]);
    }

    for (&lc, &rc) in lhs_contract.iter().zip(rhs_contract) {
        if lc >= lhs_ty.rank() || rc >= rhs_ty.rank() {
            return Err(IrError::InvalidDotGeneral {
                reason: format!("contracting dim ({lc}, {rc}) out of bounds"),
            });
        }
        if lhs_used[lc] || rhs_used[rc] {
            return Err(IrError::InvalidDotGeneral {
                reason: "dimension index appears multiple times in batching/contracting_dims"
                    .to_string(),
            });
        }
        lhs_used[lc] = true;
        rhs_used[rc] = true;
        if lhs_dims[lc] != rhs_dims[rc] {
            return Err(IrError::InvalidDotGeneral {
                reason: format!(
                    "contracting dimension size mismatch: {} vs {}",
                    lhs_dims[lc], rhs_dims[rc]
                ),
            });
        }
    }

    for (idx, &dim) in lhs_dims.iter().enumerate() {
        if !lhs_used[idx] {
            expected_dims.push(dim);
        }
    }
    for (idx, &dim) in rhs_dims.iter().enumerate() {
        if !rhs_used[idx] {
            expected_dims.push(dim);
        }
    }

    if out_ty.dims() != expected_dims.as_slice() {
        return Err(IrError::TypeMismatch {
            context: "stablehlo.dot_general output shape",
            expected: format!("{expected_dims:?}"),
            actual: format!("{:?}", out_ty.dims()),
        });
    }
    Ok(())
}

fn require_numeric(op: &'static str, dtype: DType) -> Result<(), IrError> {
    if dtype == DType::Bool {
        return Err(IrError::UnsupportedDType { op, dtype });
    }
    Ok(())
}

fn require_same_type(
    context: &'static str,
    expected: &TensorType,
    actual: &TensorType,
) -> Result<(), IrError> {
    if expected != actual {
        return Err(IrError::TypeMismatch {
            context,
            expected: expected.to_string(),
            actual: actual.to_string(),
        });
    }
    Ok(())
}

fn validate_unique_nonempty_axes(op: &'static str, axes: &[String]) -> Result<(), IrError> {
    if axes.is_empty() {
        return Err(IrError::InvalidShardyOp {
            reason: format!("{op} requires non-empty axes list"),
        });
    }
    let mut seen = BTreeSet::new();
    for ax in axes {
        if !seen.insert(ax.as_str()) {
            return Err(IrError::InvalidShardyOp {
                reason: format!("{op} contains duplicate axis {ax:?}"),
            });
        }
    }
    Ok(())
}

fn is_valid_symbol(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn is_valid_axis_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}
