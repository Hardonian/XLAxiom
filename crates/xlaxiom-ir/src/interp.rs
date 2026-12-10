// SPDX-License-Identifier: Apache-2.0

//! Global reference (`eval_reference`) and multi-device SPMD (`eval_spmd`) interpreters.

use std::collections::{BTreeMap, BTreeSet};

use xlaxiom_core::{
    bf16_bits_to_f32, f32_to_bf16_bits_rne, same_bits_or_both_nan_f32, same_sign_zero_f32,
    ulp_distance_f32, ulp_distance_f64, DType, Shape,
};

use crate::error::IrError;
use crate::ir::{
    f16_bits_to_f32, f32_to_f16_bits_rne, LiteralData, Module, OpKind, ReduceKind, SdyMesh,
    TensorSharding, TensorType, ValueId,
};
use crate::verify::verify_module;

/// Concrete runtime tensor value backed by bit-exact [`LiteralData`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorValue {
    /// Static shape and dtype.
    pub ty: TensorType,
    /// Row-major element storage.
    pub data: LiteralData,
}

impl TensorValue {
    /// Constructs a validated [`TensorValue`].
    pub fn new(ty: TensorType, data: LiteralData) -> Result<Self, IrError> {
        if ty.dtype != data.dtype() {
            return Err(IrError::LiteralDTypeMismatch {
                expected: ty.dtype,
                actual: data.dtype(),
            });
        }
        let expected = ty.shape.checked_num_elements()?;
        if data.len() != expected {
            return Err(IrError::LiteralCountMismatch {
                expected,
                actual: data.len(),
            });
        }
        if let LiteralData::Bool(bytes) = &data {
            for &b in bytes {
                if b > 1 {
                    return Err(IrError::InvalidBoolLiteral(b));
                }
            }
        }
        Ok(Self { ty, data })
    }

    /// Constructs an `f32` [`TensorValue`] preserving exact bit patterns.
    pub fn from_f32(dims: Vec<usize>, values: Vec<f32>) -> Result<Self, IrError> {
        let ty = TensorType::from_dims(dims, DType::F32)?;
        Self::new(ty, LiteralData::from_f32_slice(&values))
    }

    /// Constructs an `f32` [`TensorValue`] from raw IEEE-754 bits.
    pub fn from_f32_bits(dims: Vec<usize>, bits: Vec<u32>) -> Result<Self, IrError> {
        let ty = TensorType::from_dims(dims, DType::F32)?;
        Self::new(ty, LiteralData::F32(bits))
    }

    /// Constructs an `f64` [`TensorValue`] preserving exact bit patterns.
    pub fn from_f64(dims: Vec<usize>, values: Vec<f64>) -> Result<Self, IrError> {
        let ty = TensorType::from_dims(dims, DType::F64)?;
        Self::new(ty, LiteralData::from_f64_slice(&values))
    }

    /// Constructs an `i32` [`TensorValue`].
    pub fn from_i32(dims: Vec<usize>, values: Vec<i32>) -> Result<Self, IrError> {
        let ty = TensorType::from_dims(dims, DType::I32)?;
        Self::new(ty, LiteralData::I32(values))
    }

    /// Returns raw `f32` bits when `dtype == DType::F32`.
    #[must_use]
    pub fn as_f32_bits(&self) -> Option<&[u32]> {
        match &self.data {
            LiteralData::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Returns `f32` values when `dtype == DType::F32`.
    #[must_use]
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        self.as_f32_bits()
            .map(|bits| bits.iter().map(|&b| f32::from_bits(b)).collect())
    }
}

/// Output bundle returned by multi-device SPMD simulation [`eval_spmd`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpmdResult {
    /// Per-device local output tensors indexed as `device_outputs[device_id][output_idx]`.
    pub device_outputs: Vec<Vec<TensorValue>>,
    /// Global output tensors reassembled from per-device shards.
    pub global_outputs: Vec<TensorValue>,
    /// `true` if any output still carries unresolved `unreduced_axes`.
    pub has_unreduced_output: bool,
    /// `true` if any two replicated devices disagreed on a slice they both hold.
    pub has_replica_divergence: bool,
}

/// Evaluates `module` globally on single-device reference semantics.
pub fn eval_reference(
    module: &Module,
    inputs: &[TensorValue],
) -> Result<Vec<TensorValue>, IrError> {
    verify_module(module)?;
    validate_inputs(module, inputs)?;

    let meshes: BTreeMap<&str, &SdyMesh> =
        module.meshes.iter().map(|m| (m.name.as_str(), m)).collect();

    let mut env: BTreeMap<ValueId, (TensorValue, Option<TensorSharding>)> = BTreeMap::new();
    for (arg, val) in module.inputs.iter().zip(inputs) {
        env.insert(arg.id, (val.clone(), arg.sharding.clone()));
    }

    for op in &module.ops {
        let val = match &op.op {
            OpKind::Constant { value } => TensorValue::new(op.ty.clone(), value.clone())?,
            OpKind::Abs { input } => eval_unary(&env[input].0, UnaryOp::Abs)?,
            OpKind::Negate { input } => eval_unary(&env[input].0, UnaryOp::Negate)?,
            OpKind::Sqrt { input } => eval_unary(&env[input].0, UnaryOp::Sqrt)?,
            OpKind::Exponential { input } => eval_unary(&env[input].0, UnaryOp::Exp)?,
            OpKind::Log { input } => eval_unary(&env[input].0, UnaryOp::Log)?,
            OpKind::Sine { input } => eval_unary(&env[input].0, UnaryOp::Sin)?,
            OpKind::Cosine { input } => eval_unary(&env[input].0, UnaryOp::Cos)?,
            OpKind::Tanh { input } => eval_unary(&env[input].0, UnaryOp::Tanh)?,
            OpKind::Convert { input } => eval_convert(&env[input].0, op.ty.dtype)?,
            OpKind::Add { lhs, rhs } => eval_binary(&env[lhs].0, &env[rhs].0, BinaryOp::Add)?,
            OpKind::Subtract { lhs, rhs } => {
                eval_binary(&env[lhs].0, &env[rhs].0, BinaryOp::Subtract)?
            }
            OpKind::Multiply { lhs, rhs } => {
                eval_binary(&env[lhs].0, &env[rhs].0, BinaryOp::Multiply)?
            }
            OpKind::Divide { lhs, rhs } => eval_binary(&env[lhs].0, &env[rhs].0, BinaryOp::Divide)?,
            OpKind::Maximum { lhs, rhs } => {
                eval_binary(&env[lhs].0, &env[rhs].0, BinaryOp::Maximum)?
            }
            OpKind::Minimum { lhs, rhs } => {
                eval_binary(&env[lhs].0, &env[rhs].0, BinaryOp::Minimum)?
            }
            OpKind::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => eval_broadcast(&env[input].0, &op.ty.shape, broadcast_dimensions)?,
            OpKind::Reshape { input } => eval_reshape(&env[input].0, &op.ty.shape)?,
            OpKind::Transpose { input, permutation } => eval_transpose(&env[input].0, permutation)?,
            OpKind::DotGeneral {
                lhs,
                rhs,
                lhs_batching_dims,
                rhs_batching_dims,
                lhs_contracting_dims,
                rhs_contracting_dims,
            } => eval_dot_general(
                &env[lhs].0,
                &env[rhs].0,
                lhs_batching_dims,
                rhs_batching_dims,
                lhs_contracting_dims,
                rhs_contracting_dims,
            )?,
            OpKind::Reduce {
                input,
                dimensions,
                kind,
            } => eval_reduce(&env[input].0, dimensions, *kind)?,
            OpKind::SdyShardingConstraint { input, .. }
            | OpKind::SdyReshard { input, .. }
            | OpKind::SdyAllGather { input, .. } => env[input].0.clone(),
            OpKind::SdyAllReduce { input, axes, kind }
            | OpKind::SdyReduceScatter {
                input, axes, kind, ..
            } => {
                let (in_val, in_sharding) = &env[input];
                let unreduced = in_sharding
                    .as_ref()
                    .map_or(&[][..], |s| s.unreduced_axes.as_slice());
                let mesh_name = op
                    .sharding
                    .as_ref()
                    .map(|s| s.mesh_name.as_str())
                    .or_else(|| in_sharding.as_ref().map(|s| s.mesh_name.as_str()));

                let mut extra_factor = 1usize;
                if let Some(mname) = mesh_name {
                    if let Some(mesh) = meshes.get(mname) {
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
                    in_val.clone()
                } else {
                    eval_fold_replicated(in_val, extra_factor, *kind)?
                }
            }
        };
        env.insert(op.result, (val, op.sharding.clone()));
    }

    Ok(module.outputs.iter().map(|id| env[id].0.clone()).collect())
}

/// Evaluates `module` across all devices of its declared Shardy mesh (`eval_spmd`).
pub fn eval_spmd(module: &Module, inputs: &[TensorValue]) -> Result<SpmdResult, IrError> {
    verify_module(module)?;
    validate_inputs(module, inputs)?;

    let fallback_mesh = SdyMesh::new("_single", Vec::new());
    let mesh = module.meshes.first().unwrap_or(&fallback_mesh);
    if module.meshes.len() > 1 {
        for arg in &module.inputs {
            if let Some(s) = &arg.sharding {
                if s.mesh_name != mesh.name {
                    return Err(IrError::InterpError(format!(
                        "SPMD interpreter expects single active mesh @{}, found @{}",
                        mesh.name, s.mesh_name
                    )));
                }
            }
        }
        for op in &module.ops {
            if let Some(s) = &op.sharding {
                if s.mesh_name != mesh.name {
                    return Err(IrError::InterpError(format!(
                        "SPMD interpreter expects single active mesh @{}, found @{}",
                        mesh.name, s.mesh_name
                    )));
                }
            }
        }
    }

    let num_devices = mesh.total_devices()?;
    #[derive(Clone)]
    struct SpmdValue {
        shards: Vec<TensorValue>,
        sharding: TensorSharding,
    }

    let mut env: BTreeMap<ValueId, SpmdValue> = BTreeMap::new();
    for (arg, val) in module.inputs.iter().zip(inputs) {
        let sharding = arg
            .sharding
            .clone()
            .unwrap_or_else(|| TensorSharding::replicated(&mesh.name, arg.ty.rank()));
        let shards = shard_tensor(val, &sharding, mesh)?;
        env.insert(arg.id, SpmdValue { shards, sharding });
    }

    for op in &module.ops {
        let val = match &op.op {
            OpKind::Constant { value } => {
                let global = TensorValue::new(op.ty.clone(), value.clone())?;
                let sharding = op
                    .sharding
                    .clone()
                    .unwrap_or_else(|| TensorSharding::replicated(&mesh.name, op.ty.rank()));
                let shards = shard_tensor(&global, &sharding, mesh)?;
                SpmdValue { shards, sharding }
            }
            OpKind::Abs { input }
            | OpKind::Negate { input }
            | OpKind::Sqrt { input }
            | OpKind::Exponential { input }
            | OpKind::Log { input }
            | OpKind::Sine { input }
            | OpKind::Cosine { input }
            | OpKind::Tanh { input }
            | OpKind::Convert { input } => {
                let in_v = &env[input];
                if let Some(decl) = &op.sharding {
                    if decl.dim_shardings != in_v.sharding.dim_shardings {
                        return Err(IrError::InterpError(format!(
                            "SPMD sharding mismatch on {} between input {:?} and declared {:?}",
                            op.result, in_v.sharding.dim_shardings, decl.dim_shardings
                        )));
                    }
                }
                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    let s = match &op.op {
                        OpKind::Abs { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Abs)?,
                        OpKind::Negate { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Negate)?,
                        OpKind::Sqrt { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Sqrt)?,
                        OpKind::Exponential { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Exp)?,
                        OpKind::Log { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Log)?,
                        OpKind::Sine { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Sin)?,
                        OpKind::Cosine { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Cos)?,
                        OpKind::Tanh { .. } => eval_unary(&in_v.shards[dev], UnaryOp::Tanh)?,
                        OpKind::Convert { .. } => eval_convert(&in_v.shards[dev], op.ty.dtype)?,
                        _ => unreachable!(),
                    };
                    shards.push(s);
                }
                SpmdValue {
                    shards,
                    sharding: in_v.sharding.clone(),
                }
            }
            OpKind::Add { lhs, rhs }
            | OpKind::Subtract { lhs, rhs }
            | OpKind::Multiply { lhs, rhs }
            | OpKind::Divide { lhs, rhs }
            | OpKind::Maximum { lhs, rhs }
            | OpKind::Minimum { lhs, rhs } => {
                let l = &env[lhs];
                let r = &env[rhs];
                if l.sharding.dim_shardings != r.sharding.dim_shardings
                    || l.sharding.unreduced_axes != r.sharding.unreduced_axes
                {
                    return Err(IrError::InterpError(format!(
                        "SPMD binary operand sharding mismatch on {}",
                        op.result
                    )));
                }
                if let Some(decl) = &op.sharding {
                    if decl.dim_shardings != l.sharding.dim_shardings {
                        return Err(IrError::InterpError(format!(
                            "SPMD binary output sharding mismatch on {}",
                            op.result
                        )));
                    }
                }
                let bin = match &op.op {
                    OpKind::Add { .. } => BinaryOp::Add,
                    OpKind::Subtract { .. } => BinaryOp::Subtract,
                    OpKind::Multiply { .. } => BinaryOp::Multiply,
                    OpKind::Divide { .. } => BinaryOp::Divide,
                    OpKind::Maximum { .. } => BinaryOp::Maximum,
                    OpKind::Minimum { .. } => BinaryOp::Minimum,
                    _ => unreachable!(),
                };
                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    shards.push(eval_binary(&l.shards[dev], &r.shards[dev], bin)?);
                }
                SpmdValue {
                    shards,
                    sharding: l.sharding.clone(),
                }
            }
            OpKind::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => {
                let in_v = &env[input];
                let out_s = op
                    .sharding
                    .clone()
                    .unwrap_or_else(|| TensorSharding::replicated(&mesh.name, op.ty.rank()));
                let local_out_shape = out_s.local_shape(&op.ty.shape, mesh)?;
                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    shards.push(eval_broadcast(
                        &in_v.shards[dev],
                        &local_out_shape,
                        broadcast_dimensions,
                    )?);
                }
                SpmdValue {
                    shards,
                    sharding: out_s,
                }
            }
            OpKind::Reshape { input } => {
                let in_v = &env[input];
                if !in_v.sharding.dim_axes().is_empty() {
                    return Err(IrError::InterpError(format!(
                        "SPMD reshape requires replicated input on {}",
                        op.result
                    )));
                }
                let out_s = op
                    .sharding
                    .clone()
                    .unwrap_or_else(|| TensorSharding::replicated(&mesh.name, op.ty.rank()));
                if !out_s.dim_axes().is_empty() {
                    return Err(IrError::InterpError(format!(
                        "SPMD reshape requires replicated output on {}",
                        op.result
                    )));
                }
                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    shards.push(eval_reshape(&in_v.shards[dev], &op.ty.shape)?);
                }
                SpmdValue {
                    shards,
                    sharding: out_s,
                }
            }
            OpKind::Transpose { input, permutation } => {
                let in_v = &env[input];
                let expected_dims: Vec<_> = permutation
                    .iter()
                    .map(|&ax| in_v.sharding.dim_shardings[ax].clone())
                    .collect();
                if let Some(decl) = &op.sharding {
                    if decl.dim_shardings != expected_dims {
                        return Err(IrError::InterpError(format!(
                            "SPMD transpose sharding mismatch on {}",
                            op.result
                        )));
                    }
                }
                let out_s = TensorSharding {
                    mesh_name: mesh.name.clone(),
                    dim_shardings: expected_dims,
                    replicated_axes: in_v.sharding.replicated_axes.clone(),
                    unreduced_axes: in_v.sharding.unreduced_axes.clone(),
                };
                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    shards.push(eval_transpose(&in_v.shards[dev], permutation)?);
                }
                SpmdValue {
                    shards,
                    sharding: out_s,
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
                let l = &env[lhs];
                let r = &env[rhs];
                if !l.sharding.unreduced_axes.is_empty() || !r.sharding.unreduced_axes.is_empty() {
                    return Err(IrError::InterpError(format!(
                        "SPMD dot_general cannot consume unreduced operand on {}",
                        op.result
                    )));
                }

                let mut out_dim_shardings = Vec::new();
                for (&lb, &rb) in lhs_batching_dims.iter().zip(rhs_batching_dims) {
                    if l.sharding.dim_shardings[lb].axes != r.sharding.dim_shardings[rb].axes {
                        return Err(IrError::InterpError(format!(
                            "SPMD dot_general batching dim sharding mismatch on {}",
                            op.result
                        )));
                    }
                    out_dim_shardings.push(l.sharding.dim_shardings[lb].clone());
                }
                for ld in 0..l.sharding.dim_shardings.len() {
                    if !lhs_batching_dims.contains(&ld) && !lhs_contracting_dims.contains(&ld) {
                        out_dim_shardings.push(l.sharding.dim_shardings[ld].clone());
                    }
                }
                for rd in 0..r.sharding.dim_shardings.len() {
                    if !rhs_batching_dims.contains(&rd) && !rhs_contracting_dims.contains(&rd) {
                        out_dim_shardings.push(r.sharding.dim_shardings[rd].clone());
                    }
                }

                let mut k_axes = Vec::new();
                for (&lc, &rc) in lhs_contracting_dims.iter().zip(rhs_contracting_dims) {
                    if l.sharding.dim_shardings[lc].axes != r.sharding.dim_shardings[rc].axes {
                        return Err(IrError::InterpError(format!(
                            "SPMD dot_general contracting dim sharding mismatch on {}",
                            op.result
                        )));
                    }
                    k_axes.extend(l.sharding.dim_shardings[lc].axes.iter().cloned());
                }

                if let Some(decl) = &op.sharding {
                    if decl.dim_shardings != out_dim_shardings {
                        return Err(IrError::InterpError(format!(
                            "SPMD dot_general output sharding mismatch on {}",
                            op.result
                        )));
                    }
                }

                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    shards.push(eval_dot_general(
                        &l.shards[dev],
                        &r.shards[dev],
                        lhs_batching_dims,
                        rhs_batching_dims,
                        lhs_contracting_dims,
                        rhs_contracting_dims,
                    )?);
                }
                SpmdValue {
                    shards,
                    sharding: TensorSharding::new(&mesh.name, out_dim_shardings)
                        .with_unreduced_axes(k_axes),
                }
            }
            OpKind::Reduce {
                input,
                dimensions,
                kind,
            } => {
                let in_v = &env[input];
                let mut out_dim_shardings = Vec::new();
                let mut new_unreduced = in_v.sharding.unreduced_axes.clone();
                for (d, ds) in in_v.sharding.dim_shardings.iter().enumerate() {
                    if dimensions.contains(&d) {
                        for ax in &ds.axes {
                            if !new_unreduced.contains(ax) {
                                new_unreduced.push(ax.clone());
                            }
                        }
                    } else {
                        out_dim_shardings.push(ds.clone());
                    }
                }
                if let Some(decl) = &op.sharding {
                    if decl.dim_shardings != out_dim_shardings {
                        return Err(IrError::InterpError(format!(
                            "SPMD reduce output sharding mismatch on {}",
                            op.result
                        )));
                    }
                }
                let mut shards = Vec::with_capacity(num_devices);
                for dev in 0..num_devices {
                    shards.push(eval_reduce(&in_v.shards[dev], dimensions, *kind)?);
                }
                SpmdValue {
                    shards,
                    sharding: TensorSharding::new(&mesh.name, out_dim_shardings)
                        .with_unreduced_axes(new_unreduced),
                }
            }
            OpKind::SdyShardingConstraint { input, sharding }
            | OpKind::SdyReshard { input, sharding } => {
                let in_v = &env[input];
                let shards =
                    reshard_devices(&in_v.shards, &in_v.sharding, sharding, &op.ty.shape, mesh)?;
                SpmdValue {
                    shards,
                    sharding: sharding.clone(),
                }
            }
            OpKind::SdyAllReduce { input, axes, kind } => {
                let in_v = &env[input];
                let shards = all_reduce_devices(&in_v.shards, axes, *kind, mesh)?;
                let mut out_s = in_v.sharding.clone();
                out_s.unreduced_axes.retain(|ax| !axes.contains(ax));
                SpmdValue {
                    shards,
                    sharding: out_s,
                }
            }
            OpKind::SdyAllGather {
                input,
                gather_dim,
                axes,
            } => {
                let in_v = &env[input];
                let shards = all_gather_devices(&in_v.shards, *gather_dim, axes, mesh)?;
                let mut out_s = in_v.sharding.clone();
                let dim_axes = &mut out_s.dim_shardings[*gather_dim].axes;
                if !dim_axes.ends_with(axes.as_slice()) {
                    return Err(IrError::InterpError(format!(
                        "SPMD all_gather axes {axes:?} not trailing on dim {gather_dim}"
                    )));
                }
                dim_axes.truncate(dim_axes.len() - axes.len());
                SpmdValue {
                    shards,
                    sharding: out_s,
                }
            }
            OpKind::SdyReduceScatter {
                input,
                scatter_dim,
                axes,
                kind,
            } => {
                let in_v = &env[input];
                let reduced = all_reduce_devices(&in_v.shards, axes, *kind, mesh)?;
                let shards = scatter_devices(&reduced, *scatter_dim, axes, mesh)?;
                let mut out_s = in_v.sharding.clone();
                out_s.dim_shardings[*scatter_dim]
                    .axes
                    .extend(axes.iter().cloned());
                out_s.unreduced_axes.retain(|ax| !axes.contains(ax));
                SpmdValue {
                    shards,
                    sharding: out_s,
                }
            }
        };
        env.insert(op.result, val);
    }

    let mut device_outputs = vec![Vec::with_capacity(module.outputs.len()); num_devices];
    let mut global_outputs = Vec::with_capacity(module.outputs.len());
    let mut has_unreduced_output = false;
    let mut has_replica_divergence = false;

    for &out_id in &module.outputs {
        let spmd_val = &env[&out_id];
        let out_ty = module.type_of(out_id).expect("verified output id");
        if !spmd_val.sharding.unreduced_axes.is_empty() {
            has_unreduced_output = true;
        }
        for (dev, dev_out) in device_outputs.iter_mut().enumerate() {
            dev_out.push(spmd_val.shards[dev].clone());
        }
        let (global_out, replica_div) =
            assemble_global_from_shards(&spmd_val.shards, &spmd_val.sharding, &out_ty.shape, mesh)?;
        has_replica_divergence |= replica_div;
        global_outputs.push(global_out);
    }

    Ok(SpmdResult {
        device_outputs,
        global_outputs,
        has_unreduced_output,
        has_replica_divergence,
    })
}

/// Compares two tensor output slices under strict IEEE-754 / ULP precision contracts.
///
/// - `max_ulp == 0` with `exact_signed_zero == true` enforces bit-exact equality
///   (while allowing any two NaNs via `same_bits_or_both_nan` semantics).
/// - `max_ulp > 0` permits up to `max_ulp` ULP error on floats (used when comparing
///   reassociated parallel float contractions/reductions).
pub fn compare_outputs(
    expected: &[TensorValue],
    actual: &[TensorValue],
    max_ulp: u64,
    exact_signed_zero: bool,
) -> Result<(), String> {
    compare_outputs_with_tolerance(expected, actual, max_ulp, 0.0, 0.0, exact_signed_zero)
}

/// Compares two tensor output slices allowing either `max_ulp` ULP distance or `atol + rtol * max(|e|, |a|)`
/// finite tolerance (preserving strict NaN/Inf parity and optional exact signed-zero checks).
pub fn compare_outputs_with_tolerance(
    expected: &[TensorValue],
    actual: &[TensorValue],
    max_ulp: u64,
    rtol: f64,
    atol: f64,
    exact_signed_zero: bool,
) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err(format!(
            "output count mismatch: expected {}, got {}",
            expected.len(),
            actual.len()
        ));
    }
    for (idx, (exp, act)) in expected.iter().zip(actual).enumerate() {
        if exp.ty != act.ty {
            return Err(format!(
                "output {idx} type mismatch: expected {}, got {}",
                exp.ty, act.ty
            ));
        }
        compare_literals(
            idx,
            &exp.data,
            &act.data,
            max_ulp,
            rtol,
            atol,
            exact_signed_zero,
        )?;
    }
    Ok(())
}

fn within_tol_f64(ef: f64, af: f64, rtol: f64, atol: f64) -> bool {
    if !ef.is_finite() || !af.is_finite() {
        return false;
    }
    let diff = (ef - af).abs();
    let scale = ef.abs().max(af.abs());
    diff <= atol + rtol * scale
}

fn compare_literals(
    out_idx: usize,
    exp: &LiteralData,
    act: &LiteralData,
    max_ulp: u64,
    rtol: f64,
    atol: f64,
    exact_signed_zero: bool,
) -> Result<(), String> {
    match (exp, act) {
        (LiteralData::F32(e), LiteralData::F32(a)) => {
            for (elem, (&eb, &ab)) in e.iter().zip(a).enumerate() {
                let ef = f32::from_bits(eb);
                let af = f32::from_bits(ab);
                if exact_signed_zero && ef == 0.0 && af == 0.0 && !same_sign_zero_f32(ef, af) {
                    return Err(format!(
                        "output {out_idx}[{elem}] signed-zero mismatch: expected bits 0x{eb:08x}, got 0x{ab:08x}"
                    ));
                }
                if max_ulp == 0 && rtol == 0.0 && atol == 0.0 {
                    if !same_bits_or_both_nan_f32(ef, af) {
                        return Err(format!(
                            "output {out_idx}[{elem}] bit mismatch: expected {ef:?} (0x{eb:08x}), got {af:?} (0x{ab:08x})"
                        ));
                    }
                } else {
                    let ulp = ulp_distance_f32(ef, af);
                    if ulp > max_ulp && !within_tol_f64(f64::from(ef), f64::from(af), rtol, atol) {
                        return Err(format!(
                            "output {out_idx}[{elem}] ULP {ulp} > {max_ulp}: expected {ef:?}, got {af:?}"
                        ));
                    }
                }
            }
        }
        (LiteralData::F64(e), LiteralData::F64(a)) => {
            for (elem, (&eb, &ab)) in e.iter().zip(a).enumerate() {
                let ef = f64::from_bits(eb);
                let af = f64::from_bits(ab);
                if exact_signed_zero && ef == 0.0 && af == 0.0 && eb != ab {
                    return Err(format!(
                        "output {out_idx}[{elem}] f64 signed-zero mismatch: expected 0x{eb:016x}, got 0x{ab:016x}"
                    ));
                }
                if max_ulp == 0 && rtol == 0.0 && atol == 0.0 {
                    if !((ef.is_nan() && af.is_nan()) || eb == ab) {
                        return Err(format!(
                            "output {out_idx}[{elem}] f64 bit mismatch: expected {ef:?} (0x{eb:016x}), got {af:?} (0x{ab:016x})"
                        ));
                    }
                } else {
                    let ulp = ulp_distance_f64(ef, af);
                    if ulp > max_ulp && !within_tol_f64(ef, af, rtol, atol) {
                        return Err(format!(
                            "output {out_idx}[{elem}] f64 ULP {ulp} > {max_ulp}: expected {ef:?}, got {af:?}"
                        ));
                    }
                }
            }
        }
        (LiteralData::F16(e), LiteralData::F16(a)) => {
            for (elem, (&eb, &ab)) in e.iter().zip(a).enumerate() {
                let ef = f16_bits_to_f32(eb);
                let af = f16_bits_to_f32(ab);
                if exact_signed_zero && ef == 0.0 && af == 0.0 && eb != ab {
                    return Err(format!(
                        "output {out_idx}[{elem}] f16 signed-zero mismatch: expected 0x{eb:04x}, got 0x{ab:04x}"
                    ));
                }
                if max_ulp == 0 && rtol == 0.0 && atol == 0.0 {
                    if !((ef.is_nan() && af.is_nan()) || eb == ab) {
                        return Err(format!(
                            "output {out_idx}[{elem}] f16 bit mismatch: expected 0x{eb:04x}, got 0x{ab:04x}"
                        ));
                    }
                } else {
                    let ulp = ulp_distance_f16(eb, ab);
                    if ulp > max_ulp && !within_tol_f64(f64::from(ef), f64::from(af), rtol, atol) {
                        return Err(format!(
                            "output {out_idx}[{elem}] f16 ULP {ulp} > {max_ulp}: expected {ef:?} (0x{eb:04x}), got {af:?} (0x{ab:04x})"
                        ));
                    }
                }
            }
        }
        (LiteralData::BF16(e), LiteralData::BF16(a)) => {
            for (elem, (&eb, &ab)) in e.iter().zip(a).enumerate() {
                let ef = bf16_bits_to_f32(eb);
                let af = bf16_bits_to_f32(ab);
                if exact_signed_zero && ef == 0.0 && af == 0.0 && eb != ab {
                    return Err(format!(
                        "output {out_idx}[{elem}] bf16 signed-zero mismatch: expected 0x{eb:04x}, got 0x{ab:04x}"
                    ));
                }
                if max_ulp == 0 && rtol == 0.0 && atol == 0.0 {
                    if !((ef.is_nan() && af.is_nan()) || eb == ab) {
                        return Err(format!(
                            "output {out_idx}[{elem}] bf16 bit mismatch: expected 0x{eb:04x}, got 0x{ab:04x}"
                        ));
                    }
                } else {
                    let ulp = if ef.is_nan() && af.is_nan() {
                        0
                    } else if ef.is_nan() || af.is_nan() {
                        u64::MAX
                    } else {
                        ulp_distance_f32(ef, af) >> 16
                    };
                    if ulp > max_ulp && !within_tol_f64(f64::from(ef), f64::from(af), rtol, atol) {
                        return Err(format!(
                            "output {out_idx}[{elem}] bf16 ULP {ulp} > {max_ulp}: expected {ef:?}, got {af:?}"
                        ));
                    }
                }
            }
        }
        (LiteralData::I32(e), LiteralData::I32(a)) => {
            if e != a {
                return Err(format!("output {out_idx} i32 mismatch"));
            }
        }
        (LiteralData::I64(e), LiteralData::I64(a)) => {
            if e != a {
                return Err(format!("output {out_idx} i64 mismatch"));
            }
        }
        (LiteralData::Bool(e), LiteralData::Bool(a)) => {
            if e != a {
                return Err(format!("output {out_idx} bool mismatch"));
            }
        }
        _ => return Err(format!("output {out_idx} literal dtype mismatch")),
    }
    Ok(())
}

fn ulp_distance_f16(a_bits: u16, b_bits: u16) -> u64 {
    let a_nan = (a_bits & 0x7fff) > 0x7c00;
    let b_nan = (b_bits & 0x7fff) > 0x7c00;
    match (a_nan, b_nan) {
        (true, true) => 0,
        (true, false) | (false, true) => u64::MAX,
        (false, false) => {
            let ord = |bits: u16| -> i32 {
                let mag = i32::from(bits & 0x7fff);
                if (bits & 0x8000) != 0 {
                    -mag
                } else {
                    mag
                }
            };
            u64::from(ord(a_bits).abs_diff(ord(b_bits)))
        }
    }
}

fn validate_inputs(module: &Module, inputs: &[TensorValue]) -> Result<(), IrError> {
    if inputs.len() != module.inputs.len() {
        return Err(IrError::InterpError(format!(
            "expected {} inputs, got {}",
            module.inputs.len(),
            inputs.len()
        )));
    }
    for (idx, (arg, val)) in module.inputs.iter().zip(inputs).enumerate() {
        if val.ty != arg.ty {
            return Err(IrError::InterpError(format!(
                "input {idx} type mismatch: expected {}, got {}",
                arg.ty, val.ty
            )));
        }
        let expected = arg.ty.shape.checked_num_elements()?;
        if val.data.len() != expected {
            return Err(IrError::LiteralCountMismatch {
                expected,
                actual: val.data.len(),
            });
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum UnaryOp {
    Abs,
    Negate,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
}

#[derive(Clone, Copy)]
enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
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
fn apply_unary_f32(v: f32, op: UnaryOp) -> f32 {
    match op {
        UnaryOp::Abs => v.abs(),
        UnaryOp::Negate => -v,
        UnaryOp::Sqrt => v.sqrt(),
        UnaryOp::Exp => v.exp(),
        UnaryOp::Log => v.ln(),
        UnaryOp::Sin => v.sin(),
        UnaryOp::Cos => v.cos(),
        UnaryOp::Tanh => v.tanh(),
    }
}

#[inline]
fn apply_unary_f64(v: f64, op: UnaryOp) -> f64 {
    match op {
        UnaryOp::Abs => v.abs(),
        UnaryOp::Negate => -v,
        UnaryOp::Sqrt => v.sqrt(),
        UnaryOp::Exp => v.exp(),
        UnaryOp::Log => v.ln(),
        UnaryOp::Sin => v.sin(),
        UnaryOp::Cos => v.cos(),
        UnaryOp::Tanh => v.tanh(),
    }
}

#[inline]
fn apply_binary_f32(a: f32, b: f32, op: BinaryOp) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Subtract => a - b,
        BinaryOp::Multiply => a * b,
        BinaryOp::Divide => a / b,
        BinaryOp::Maximum => ieee_max_f32(a, b),
        BinaryOp::Minimum => ieee_min_f32(a, b),
    }
}

#[inline]
fn apply_binary_f64(a: f64, b: f64, op: BinaryOp) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Subtract => a - b,
        BinaryOp::Multiply => a * b,
        BinaryOp::Divide => a / b,
        BinaryOp::Maximum => ieee_max_f64(a, b),
        BinaryOp::Minimum => ieee_min_f64(a, b),
    }
}

fn eval_unary(input: &TensorValue, op: UnaryOp) -> Result<TensorValue, IrError> {
    let data = match &input.data {
        LiteralData::F16(v) => LiteralData::F16(
            v.iter()
                .map(|&b| f32_to_f16_bits_rne(apply_unary_f32(f16_bits_to_f32(b), op)))
                .collect(),
        ),
        LiteralData::BF16(v) => LiteralData::BF16(
            v.iter()
                .map(|&b| f32_to_bf16_bits_rne(apply_unary_f32(bf16_bits_to_f32(b), op)))
                .collect(),
        ),
        LiteralData::F32(v) => LiteralData::F32(
            v.iter()
                .map(|&b| apply_unary_f32(f32::from_bits(b), op).to_bits())
                .collect(),
        ),
        LiteralData::F64(v) => LiteralData::F64(
            v.iter()
                .map(|&b| apply_unary_f64(f64::from_bits(b), op).to_bits())
                .collect(),
        ),
        LiteralData::I32(v) => {
            let mut out = Vec::with_capacity(v.len());
            for &x in v {
                out.push(match op {
                    UnaryOp::Abs => x.wrapping_abs(),
                    UnaryOp::Negate => x.wrapping_neg(),
                    _ => {
                        return Err(IrError::UnsupportedDType {
                            op: "transcendental",
                            dtype: DType::I32,
                        })
                    }
                });
            }
            LiteralData::I32(out)
        }
        LiteralData::I64(v) => {
            let mut out = Vec::with_capacity(v.len());
            for &x in v {
                out.push(match op {
                    UnaryOp::Abs => x.wrapping_abs(),
                    UnaryOp::Negate => x.wrapping_neg(),
                    _ => {
                        return Err(IrError::UnsupportedDType {
                            op: "transcendental",
                            dtype: DType::I64,
                        })
                    }
                });
            }
            LiteralData::I64(out)
        }
        LiteralData::Bool(_) => {
            return Err(IrError::UnsupportedDType {
                op: "unary",
                dtype: DType::Bool,
            })
        }
    };
    TensorValue::new(input.ty.clone(), data)
}

fn eval_binary(lhs: &TensorValue, rhs: &TensorValue, op: BinaryOp) -> Result<TensorValue, IrError> {
    if lhs.ty != rhs.ty {
        return Err(IrError::TypeMismatch {
            context: "eval_binary",
            expected: lhs.ty.to_string(),
            actual: rhs.ty.to_string(),
        });
    }
    let data = match (&lhs.data, &rhs.data) {
        (LiteralData::F16(l), LiteralData::F16(r)) => LiteralData::F16(
            l.iter()
                .zip(r)
                .map(|(&a, &b)| {
                    f32_to_f16_bits_rne(apply_binary_f32(
                        f16_bits_to_f32(a),
                        f16_bits_to_f32(b),
                        op,
                    ))
                })
                .collect(),
        ),
        (LiteralData::BF16(l), LiteralData::BF16(r)) => LiteralData::BF16(
            l.iter()
                .zip(r)
                .map(|(&a, &b)| {
                    f32_to_bf16_bits_rne(apply_binary_f32(
                        bf16_bits_to_f32(a),
                        bf16_bits_to_f32(b),
                        op,
                    ))
                })
                .collect(),
        ),
        (LiteralData::F32(l), LiteralData::F32(r)) => LiteralData::F32(
            l.iter()
                .zip(r)
                .map(|(&a, &b)| {
                    apply_binary_f32(f32::from_bits(a), f32::from_bits(b), op).to_bits()
                })
                .collect(),
        ),
        (LiteralData::F64(l), LiteralData::F64(r)) => LiteralData::F64(
            l.iter()
                .zip(r)
                .map(|(&a, &b)| {
                    apply_binary_f64(f64::from_bits(a), f64::from_bits(b), op).to_bits()
                })
                .collect(),
        ),
        (LiteralData::I32(l), LiteralData::I32(r)) => {
            let mut out = Vec::with_capacity(l.len());
            for (&a, &b) in l.iter().zip(r) {
                out.push(match op {
                    BinaryOp::Add => a.wrapping_add(b),
                    BinaryOp::Subtract => a.wrapping_sub(b),
                    BinaryOp::Multiply => a.wrapping_mul(b),
                    BinaryOp::Divide => {
                        if b == 0 {
                            return Err(IrError::DivisionByZero);
                        }
                        a.wrapping_div(b)
                    }
                    BinaryOp::Maximum => a.max(b),
                    BinaryOp::Minimum => a.min(b),
                });
            }
            LiteralData::I32(out)
        }
        (LiteralData::I64(l), LiteralData::I64(r)) => {
            let mut out = Vec::with_capacity(l.len());
            for (&a, &b) in l.iter().zip(r) {
                out.push(match op {
                    BinaryOp::Add => a.wrapping_add(b),
                    BinaryOp::Subtract => a.wrapping_sub(b),
                    BinaryOp::Multiply => a.wrapping_mul(b),
                    BinaryOp::Divide => {
                        if b == 0 {
                            return Err(IrError::DivisionByZero);
                        }
                        a.wrapping_div(b)
                    }
                    BinaryOp::Maximum => a.max(b),
                    BinaryOp::Minimum => a.min(b),
                });
            }
            LiteralData::I64(out)
        }
        _ => {
            return Err(IrError::UnsupportedDType {
                op: "binary",
                dtype: lhs.ty.dtype,
            })
        }
    };
    TensorValue::new(lhs.ty.clone(), data)
}

fn eval_convert(input: &TensorValue, target: DType) -> Result<TensorValue, IrError> {
    if input.ty.dtype == target {
        return Ok(input.clone());
    }
    let len = input.data.len();
    let mut as_f64 = Vec::with_capacity(len);
    match &input.data {
        LiteralData::F16(v) => as_f64.extend(v.iter().map(|&b| f64::from(f16_bits_to_f32(b)))),
        LiteralData::BF16(v) => as_f64.extend(v.iter().map(|&b| f64::from(bf16_bits_to_f32(b)))),
        LiteralData::F32(v) => as_f64.extend(v.iter().map(|&b| f64::from(f32::from_bits(b)))),
        LiteralData::F64(v) => as_f64.extend(v.iter().map(|&b| f64::from_bits(b))),
        LiteralData::I32(v) => as_f64.extend(v.iter().map(|&x| f64::from(x))),
        LiteralData::I64(v) => as_f64.extend(v.iter().map(|&x| x as f64)),
        LiteralData::Bool(v) => as_f64.extend(v.iter().map(|&b| if b == 0 { 0.0 } else { 1.0 })),
    }
    let data = match target {
        DType::F16 => LiteralData::F16(
            as_f64
                .iter()
                .map(|&v| f32_to_f16_bits_rne(v as f32))
                .collect(),
        ),
        DType::BF16 => LiteralData::BF16(
            as_f64
                .iter()
                .map(|&v| f32_to_bf16_bits_rne(v as f32))
                .collect(),
        ),
        DType::F32 => LiteralData::F32(as_f64.iter().map(|&v| (v as f32).to_bits()).collect()),
        DType::F64 => LiteralData::F64(as_f64.iter().map(|&v| v.to_bits()).collect()),
        DType::I32 => match &input.data {
            LiteralData::I64(v) => LiteralData::I32(v.iter().map(|&x| x as i32).collect()),
            LiteralData::Bool(v) => LiteralData::I32(v.iter().map(|&b| i32::from(b)).collect()),
            _ => LiteralData::I32(as_f64.iter().map(|&v| v as i32).collect()),
        },
        DType::I64 => match &input.data {
            LiteralData::I32(v) => LiteralData::I64(v.iter().map(|&x| i64::from(x)).collect()),
            LiteralData::Bool(v) => LiteralData::I64(v.iter().map(|&b| i64::from(b)).collect()),
            _ => LiteralData::I64(as_f64.iter().map(|&v| v as i64).collect()),
        },
        DType::Bool => match &input.data {
            LiteralData::I32(v) => LiteralData::Bool(v.iter().map(|&x| u8::from(x != 0)).collect()),
            LiteralData::I64(v) => LiteralData::Bool(v.iter().map(|&x| u8::from(x != 0)).collect()),
            _ => LiteralData::Bool(as_f64.iter().map(|&v| u8::from(v != 0.0)).collect()),
        },
    };
    TensorValue::new(TensorType::new(input.ty.shape.clone(), target), data)
}

fn strides_for(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    let mut stride = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] = stride;
        stride *= dims[i];
    }
    strides
}

fn gather_by_indices(data: &LiteralData, indices: &[usize]) -> LiteralData {
    match data {
        LiteralData::F16(v) => LiteralData::F16(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::BF16(v) => LiteralData::BF16(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::F32(v) => LiteralData::F32(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::F64(v) => LiteralData::F64(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::I32(v) => LiteralData::I32(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::I64(v) => LiteralData::I64(indices.iter().map(|&i| v[i]).collect()),
        LiteralData::Bool(v) => LiteralData::Bool(indices.iter().map(|&i| v[i]).collect()),
    }
}

fn eval_reshape(input: &TensorValue, out_shape: &Shape) -> Result<TensorValue, IrError> {
    TensorValue::new(
        TensorType::new(out_shape.clone(), input.ty.dtype),
        input.data.clone(),
    )
}

fn eval_broadcast(
    input: &TensorValue,
    out_shape: &Shape,
    broadcast_dims: &[usize],
) -> Result<TensorValue, IrError> {
    let out_dims = out_shape.dims();
    let in_dims = input.ty.dims();
    let in_strides = strides_for(in_dims);
    let out_elems = out_shape.checked_num_elements()?;
    let mut indices = Vec::with_capacity(out_elems);

    let mut out_coords = vec![0usize; out_dims.len()];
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
        indices.push(in_linear);
    }
    let data = gather_by_indices(&input.data, &indices);
    TensorValue::new(TensorType::new(out_shape.clone(), input.ty.dtype), data)
}

fn eval_transpose(input: &TensorValue, permutation: &[usize]) -> Result<TensorValue, IrError> {
    let in_dims = input.ty.dims();
    let out_dims: Vec<usize> = permutation.iter().map(|&ax| in_dims[ax]).collect();
    let out_shape = Shape::new(out_dims)?;
    let in_strides = strides_for(in_dims);
    let out_elems = out_shape.checked_num_elements()?;
    let mut indices = Vec::with_capacity(out_elems);
    let mut out_coords = vec![0usize; out_shape.rank()];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_shape.rank()).rev() {
            out_coords[d] = rem % out_shape.dims()[d];
            rem /= out_shape.dims()[d];
        }
        let mut in_linear = 0usize;
        for (out_d, &in_d) in permutation.iter().enumerate() {
            in_linear += out_coords[out_d] * in_strides[in_d];
        }
        indices.push(in_linear);
    }

    let data = gather_by_indices(&input.data, &indices);
    TensorValue::new(TensorType::new(out_shape, input.ty.dtype), data)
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

fn get_scalar(data: &LiteralData, idx: usize) -> Result<ElemScalar, IrError> {
    Ok(match data {
        LiteralData::F16(v) => ElemScalar::F16(v[idx]),
        LiteralData::BF16(v) => ElemScalar::BF16(v[idx]),
        LiteralData::F32(v) => ElemScalar::F32(f32::from_bits(v[idx])),
        LiteralData::F64(v) => ElemScalar::F64(f64::from_bits(v[idx])),
        LiteralData::I32(v) => ElemScalar::I32(v[idx]),
        LiteralData::I64(v) => ElemScalar::I64(v[idx]),
        LiteralData::Bool(_) => {
            return Err(IrError::UnsupportedDType {
                op: "scalar",
                dtype: DType::Bool,
            })
        }
    })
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

fn collect_scalars(dtype: DType, scalars: Vec<ElemScalar>) -> LiteralData {
    match dtype {
        DType::F16 => LiteralData::F16(
            scalars
                .into_iter()
                .map(|s| match s {
                    ElemScalar::F16(b) => b,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        DType::BF16 => LiteralData::BF16(
            scalars
                .into_iter()
                .map(|s| match s {
                    ElemScalar::BF16(b) => b,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        DType::F32 => LiteralData::F32(
            scalars
                .into_iter()
                .map(|s| match s {
                    ElemScalar::F32(v) => v.to_bits(),
                    _ => unreachable!(),
                })
                .collect(),
        ),
        DType::F64 => LiteralData::F64(
            scalars
                .into_iter()
                .map(|s| match s {
                    ElemScalar::F64(v) => v.to_bits(),
                    _ => unreachable!(),
                })
                .collect(),
        ),
        DType::I32 => LiteralData::I32(
            scalars
                .into_iter()
                .map(|s| match s {
                    ElemScalar::I32(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        DType::I64 => LiteralData::I64(
            scalars
                .into_iter()
                .map(|s| match s {
                    ElemScalar::I64(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        DType::Bool => unreachable!(),
    }
}

fn eval_dot_general(
    lhs: &TensorValue,
    rhs: &TensorValue,
    lhs_batch: &[usize],
    rhs_batch: &[usize],
    lhs_contract: &[usize],
    rhs_contract: &[usize],
) -> Result<TensorValue, IrError> {
    let l_dims = lhs.ty.dims();
    let r_dims = rhs.ty.dims();
    let l_strides = strides_for(l_dims);
    let r_strides = strides_for(r_dims);

    let l_non: Vec<usize> = (0..l_dims.len())
        .filter(|d| !lhs_batch.contains(d) && !lhs_contract.contains(d))
        .collect();
    let r_non: Vec<usize> = (0..r_dims.len())
        .filter(|d| !rhs_batch.contains(d) && !rhs_contract.contains(d))
        .collect();

    let mut out_dims = Vec::new();
    for &lb in lhs_batch {
        out_dims.push(l_dims[lb]);
    }
    for &ln in &l_non {
        out_dims.push(l_dims[ln]);
    }
    for &rn in &r_non {
        out_dims.push(r_dims[rn]);
    }
    let out_shape = Shape::new(out_dims)?;
    let out_elems = out_shape.checked_num_elements()?;

    let mut contract_total = 1usize;
    let contract_sizes: Vec<usize> = lhs_contract.iter().map(|&lc| l_dims[lc]).collect();
    for &sz in &contract_sizes {
        contract_total *= sz;
    }

    let mut out_scalars = Vec::with_capacity(out_elems);
    let mut out_coords = vec![0usize; out_shape.rank()];
    let mut k_coords = vec![0usize; contract_sizes.len()];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_shape.rank()).rev() {
            out_coords[d] = rem % out_shape.dims()[d];
            rem /= out_shape.dims()[d];
        }
        let mut l_base = 0usize;
        let mut r_base = 0usize;
        let mut pos = 0usize;
        for (&lb, &rb) in lhs_batch.iter().zip(rhs_batch) {
            l_base += out_coords[pos] * l_strides[lb];
            r_base += out_coords[pos] * r_strides[rb];
            pos += 1;
        }
        for &ln in &l_non {
            l_base += out_coords[pos] * l_strides[ln];
            pos += 1;
        }
        for &rn in &r_non {
            r_base += out_coords[pos] * r_strides[rn];
            pos += 1;
        }

        let mut acc: Option<ElemScalar> = None;
        for k_linear in 0..contract_total {
            let mut krem = k_linear;
            for d in (0..contract_sizes.len()).rev() {
                k_coords[d] = krem % contract_sizes[d];
                krem /= contract_sizes[d];
            }
            let mut l_idx = l_base;
            let mut r_idx = r_base;
            for (k_i, (&lc, &rc)) in lhs_contract.iter().zip(rhs_contract).enumerate() {
                l_idx += k_coords[k_i] * l_strides[lc];
                r_idx += k_coords[k_i] * r_strides[rc];
            }
            let prod = scalar_mul(get_scalar(&lhs.data, l_idx)?, get_scalar(&rhs.data, r_idx)?);
            acc = Some(match acc {
                None => prod,
                Some(prev) => scalar_reduce(ReduceKind::Add, prev, prod),
            });
        }
        out_scalars.push(acc.expect("contracting dimensions are >= 1"));
    }

    TensorValue::new(
        TensorType::new(out_shape, lhs.ty.dtype),
        collect_scalars(lhs.ty.dtype, out_scalars),
    )
}

fn eval_reduce(
    input: &TensorValue,
    dimensions: &[usize],
    kind: ReduceKind,
) -> Result<TensorValue, IrError> {
    if dimensions.is_empty() {
        return Ok(input.clone());
    }
    let in_dims = input.ty.dims();
    let in_strides = strides_for(in_dims);
    let red_set: BTreeSet<usize> = dimensions.iter().copied().collect();
    let surviving: Vec<usize> = (0..in_dims.len())
        .filter(|d| !red_set.contains(d))
        .collect();
    let out_dims: Vec<usize> = surviving.iter().map(|&d| in_dims[d]).collect();
    let out_shape = Shape::new(out_dims)?;
    let out_elems = out_shape.checked_num_elements()?;

    let mut red_total = 1usize;
    for &d in dimensions {
        red_total *= in_dims[d];
    }

    let mut out_scalars = Vec::with_capacity(out_elems);
    let mut out_coords = vec![0usize; out_shape.rank()];
    let mut r_coords = vec![0usize; dimensions.len()];

    for linear in 0..out_elems {
        let mut rem = linear;
        for d in (0..out_shape.rank()).rev() {
            out_coords[d] = rem % out_shape.dims()[d];
            rem /= out_shape.dims()[d];
        }
        let mut base = 0usize;
        for (out_d, &in_d) in surviving.iter().enumerate() {
            base += out_coords[out_d] * in_strides[in_d];
        }

        let mut acc: Option<ElemScalar> = None;
        for r_lin in 0..red_total {
            let mut r_rem = r_lin;
            for d in (0..dimensions.len()).rev() {
                let sz = in_dims[dimensions[d]];
                r_coords[d] = r_rem % sz;
                r_rem /= sz;
            }
            let mut idx = base;
            for (r_i, &in_d) in dimensions.iter().enumerate() {
                idx += r_coords[r_i] * in_strides[in_d];
            }
            let val = get_scalar(&input.data, idx)?;
            acc = Some(match acc {
                None => val,
                Some(prev) => scalar_reduce(kind, prev, val),
            });
        }
        out_scalars.push(acc.expect("reduced dimensions are >= 1"));
    }

    TensorValue::new(
        TensorType::new(out_shape, input.ty.dtype),
        collect_scalars(input.ty.dtype, out_scalars),
    )
}

fn eval_fold_replicated(
    input: &TensorValue,
    factor: usize,
    kind: ReduceKind,
) -> Result<TensorValue, IrError> {
    let len = input.data.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let s = get_scalar(&input.data, i)?;
        let mut acc = s;
        for _ in 1..factor {
            acc = scalar_reduce(kind, acc, s);
        }
        out.push(acc);
    }
    TensorValue::new(input.ty.clone(), collect_scalars(input.ty.dtype, out))
}

fn shard_offsets_for_device(
    device_id: usize,
    global_shape: &Shape,
    sharding: &TensorSharding,
    mesh: &SdyMesh,
) -> Result<(Shape, Vec<usize>), IrError> {
    let local_shape = sharding.local_shape(global_shape, mesh)?;
    let coords = mesh.device_coords(device_id).ok_or_else(|| {
        IrError::InterpError(format!("device_id {device_id} out of bounds for mesh"))
    })?;
    let mut starts = Vec::with_capacity(global_shape.rank());
    for (dim_idx, dim_s) in sharding.dim_shardings.iter().enumerate() {
        let mut shard_idx = 0usize;
        for ax in &dim_s.axes {
            let (ax_idx, ax_def) = mesh.axis(ax).ok_or_else(|| IrError::UnknownMeshAxis {
                mesh: mesh.name.clone(),
                axis: ax.clone(),
            })?;
            shard_idx = shard_idx * ax_def.size + coords[ax_idx];
        }
        starts.push(shard_idx * local_shape.dims()[dim_idx]);
    }
    Ok((local_shape, starts))
}

fn shard_tensor(
    global: &TensorValue,
    sharding: &TensorSharding,
    mesh: &SdyMesh,
) -> Result<Vec<TensorValue>, IrError> {
    let num_devices = mesh.total_devices()?;
    let g_dims = global.ty.dims();
    let g_strides = strides_for(g_dims);
    let mut result = Vec::with_capacity(num_devices);

    for dev in 0..num_devices {
        let (local_shape, starts) =
            shard_offsets_for_device(dev, &global.ty.shape, sharding, mesh)?;
        let l_elems = local_shape.checked_num_elements()?;
        let mut indices = Vec::with_capacity(l_elems);
        let mut l_coords = vec![0usize; local_shape.rank()];
        for l_lin in 0..l_elems {
            let mut rem = l_lin;
            for d in (0..local_shape.rank()).rev() {
                l_coords[d] = rem % local_shape.dims()[d];
                rem /= local_shape.dims()[d];
            }
            let mut g_lin = 0usize;
            for d in 0..local_shape.rank() {
                g_lin += (starts[d] + l_coords[d]) * g_strides[d];
            }
            indices.push(g_lin);
        }
        let data = gather_by_indices(&global.data, &indices);
        result.push(TensorValue::new(
            TensorType::new(local_shape, global.ty.dtype),
            data,
        )?);
    }
    Ok(result)
}

fn assemble_global_from_shards(
    shards: &[TensorValue],
    sharding: &TensorSharding,
    global_shape: &Shape,
    mesh: &SdyMesh,
) -> Result<(TensorValue, bool), IrError> {
    let dtype = shards[0].ty.dtype;
    let g_dims = global_shape.dims();
    let g_elems = global_shape.checked_num_elements()?;
    let g_strides = strides_for(g_dims);
    let num_devices = mesh.total_devices()?;

    let mut assigned = vec![false; g_elems];
    let mut source_indices: Vec<Option<(usize, usize)>> = vec![None; g_elems];
    let mut replica_divergence = false;

    for dev in 0..num_devices {
        let (local_shape, starts) = shard_offsets_for_device(dev, global_shape, sharding, mesh)?;
        let l_elems = local_shape.checked_num_elements()?;
        let mut l_coords = vec![0usize; local_shape.rank()];
        for l_lin in 0..l_elems {
            let mut rem = l_lin;
            for d in (0..local_shape.rank()).rev() {
                l_coords[d] = rem % local_shape.dims()[d];
                rem /= local_shape.dims()[d];
            }
            let mut g_lin = 0usize;
            for d in 0..local_shape.rank() {
                g_lin += (starts[d] + l_coords[d]) * g_strides[d];
            }
            if !assigned[g_lin] {
                assigned[g_lin] = true;
                source_indices[g_lin] = Some((dev, l_lin));
            } else if let Some((first_dev, first_lin)) = source_indices[g_lin] {
                if !elem_equal_for_replica(
                    &shards[first_dev].data,
                    first_lin,
                    &shards[dev].data,
                    l_lin,
                ) {
                    replica_divergence = true;
                }
            }
        }
    }

    let data = gather_across_devices(dtype, shards, &source_indices);
    Ok((
        TensorValue::new(TensorType::new(global_shape.clone(), dtype), data)?,
        replica_divergence,
    ))
}

fn elem_equal_for_replica(a: &LiteralData, ia: usize, b: &LiteralData, ib: usize) -> bool {
    match (a, b) {
        (LiteralData::F16(x), LiteralData::F16(y)) => {
            let fx = f16_bits_to_f32(x[ia]);
            let fy = f16_bits_to_f32(y[ib]);
            (fx.is_nan() && fy.is_nan()) || x[ia] == y[ib]
        }
        (LiteralData::BF16(x), LiteralData::BF16(y)) => {
            let fx = bf16_bits_to_f32(x[ia]);
            let fy = bf16_bits_to_f32(y[ib]);
            (fx.is_nan() && fy.is_nan()) || x[ia] == y[ib]
        }
        (LiteralData::F32(x), LiteralData::F32(y)) => {
            same_bits_or_both_nan_f32(f32::from_bits(x[ia]), f32::from_bits(y[ib]))
        }
        (LiteralData::F64(x), LiteralData::F64(y)) => {
            let fx = f64::from_bits(x[ia]);
            let fy = f64::from_bits(y[ib]);
            (fx.is_nan() && fy.is_nan()) || x[ia] == y[ib]
        }
        (LiteralData::I32(x), LiteralData::I32(y)) => x[ia] == y[ib],
        (LiteralData::I64(x), LiteralData::I64(y)) => x[ia] == y[ib],
        (LiteralData::Bool(x), LiteralData::Bool(y)) => x[ia] == y[ib],
        _ => false,
    }
}

fn gather_across_devices(
    dtype: DType,
    shards: &[TensorValue],
    sources: &[Option<(usize, usize)>],
) -> LiteralData {
    match dtype {
        DType::F16 => LiteralData::F16(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::F16(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
        DType::BF16 => LiteralData::BF16(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::BF16(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
        DType::F32 => LiteralData::F32(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::F32(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
        DType::F64 => LiteralData::F64(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::F64(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
        DType::I32 => LiteralData::I32(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::I32(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
        DType::I64 => LiteralData::I64(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::I64(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
        DType::Bool => LiteralData::Bool(
            sources
                .iter()
                .map(|s| {
                    let (dev, idx) = s.expect("complete global coverage");
                    match &shards[dev].data {
                        LiteralData::Bool(v) => v[idx],
                        _ => unreachable!(),
                    }
                })
                .collect(),
        ),
    }
}

fn reshard_devices(
    shards: &[TensorValue],
    src_sharding: &TensorSharding,
    dst_sharding: &TensorSharding,
    global_shape: &Shape,
    mesh: &SdyMesh,
) -> Result<Vec<TensorValue>, IrError> {
    if src_sharding == dst_sharding {
        return Ok(shards.to_vec());
    }
    if src_sharding.unreduced_axes.is_empty() {
        let (global, _) = assemble_global_from_shards(shards, src_sharding, global_shape, mesh)?;
        return shard_tensor(&global, dst_sharding, mesh);
    }

    // Group devices by unreduced coordinate tuple so each partial sum group reshards independently.
    let num_devices = mesh.total_devices()?;
    let unred_indices: Vec<usize> = src_sharding
        .unreduced_axes
        .iter()
        .filter_map(|ax| mesh.axis(ax).map(|(i, _)| i))
        .collect();
    let mut groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
    for dev in 0..num_devices {
        let coords = mesh.device_coords(dev).expect("valid dev");
        let key: Vec<usize> = unred_indices.iter().map(|&i| coords[i]).collect();
        groups.entry(key).or_default().push(dev);
    }

    let mut out_shards: Vec<Option<TensorValue>> = vec![None; num_devices];
    let g_dims = global_shape.dims();
    let g_elems = global_shape.checked_num_elements()?;
    let g_strides = strides_for(g_dims);
    let dtype = shards[0].ty.dtype;

    for (_key, group_devs) in groups {
        let mut source_indices: Vec<Option<(usize, usize)>> = vec![None; g_elems];
        for &dev in &group_devs {
            let (local_shape, starts) =
                shard_offsets_for_device(dev, global_shape, src_sharding, mesh)?;
            let l_elems = local_shape.checked_num_elements()?;
            let mut l_coords = vec![0usize; local_shape.rank()];
            for l_lin in 0..l_elems {
                let mut rem = l_lin;
                for d in (0..local_shape.rank()).rev() {
                    l_coords[d] = rem % local_shape.dims()[d];
                    rem /= local_shape.dims()[d];
                }
                let mut g_lin = 0usize;
                for d in 0..local_shape.rank() {
                    g_lin += (starts[d] + l_coords[d]) * g_strides[d];
                }
                if source_indices[g_lin].is_none() {
                    source_indices[g_lin] = Some((dev, l_lin));
                }
            }
        }
        let global_data = gather_across_devices(dtype, shards, &source_indices);
        let global_val =
            TensorValue::new(TensorType::new(global_shape.clone(), dtype), global_data)?;
        let resharded_all = shard_tensor(&global_val, dst_sharding, mesh)?;
        for dev in group_devs {
            out_shards[dev] = Some(resharded_all[dev].clone());
        }
    }

    Ok(out_shards.into_iter().map(Option::unwrap).collect())
}

fn collective_partner_groups(axes: &[String], mesh: &SdyMesh) -> Result<Vec<Vec<usize>>, IrError> {
    let num_devices = mesh.total_devices()?;
    let axis_indices: Vec<usize> = axes
        .iter()
        .map(|ax| {
            mesh.axis(ax)
                .map(|(idx, _)| idx)
                .ok_or_else(|| IrError::UnknownMeshAxis {
                    mesh: mesh.name.clone(),
                    axis: ax.clone(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut groups: BTreeMap<Vec<usize>, Vec<(Vec<usize>, usize)>> = BTreeMap::new();
    for dev in 0..num_devices {
        let coords = mesh.device_coords(dev).expect("valid dev");
        let fixed_key: Vec<usize> = coords
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (!axis_indices.contains(&i)).then_some(c))
            .collect();
        let group_key: Vec<usize> = axis_indices.iter().map(|&i| coords[i]).collect();
        groups.entry(fixed_key).or_default().push((group_key, dev));
    }

    let mut result = Vec::with_capacity(groups.len());
    for (_, mut members) in groups {
        members.sort_by(|a, b| a.0.cmp(&b.0));
        result.push(members.into_iter().map(|(_, dev)| dev).collect());
    }
    Ok(result)
}

fn all_reduce_devices(
    shards: &[TensorValue],
    axes: &[String],
    kind: ReduceKind,
    mesh: &SdyMesh,
) -> Result<Vec<TensorValue>, IrError> {
    let groups = collective_partner_groups(axes, mesh)?;
    let mut out_shards: Vec<Option<TensorValue>> = vec![None; shards.len()];

    for group in groups {
        let first_dev = group[0];
        let ty = shards[first_dev].ty.clone();
        let len = shards[first_dev].data.len();
        let mut acc_scalars = Vec::with_capacity(len);
        for i in 0..len {
            let mut acc = get_scalar(&shards[first_dev].data, i)?;
            for &dev in &group[1..] {
                let rhs = get_scalar(&shards[dev].data, i)?;
                acc = scalar_reduce(kind, acc, rhs);
            }
            acc_scalars.push(acc);
        }
        let reduced = TensorValue::new(ty.clone(), collect_scalars(ty.dtype, acc_scalars))?;
        for dev in group {
            out_shards[dev] = Some(reduced.clone());
        }
    }

    Ok(out_shards.into_iter().map(Option::unwrap).collect())
}

fn all_gather_devices(
    shards: &[TensorValue],
    gather_dim: usize,
    axes: &[String],
    mesh: &SdyMesh,
) -> Result<Vec<TensorValue>, IrError> {
    let groups = collective_partner_groups(axes, mesh)?;
    let mut out_shards: Vec<Option<TensorValue>> = vec![None; shards.len()];

    for group in groups {
        let factor = group.len();
        let local_ty = &shards[group[0]].ty;
        let l_dims = local_ty.dims();
        let mut g_dims = l_dims.to_vec();
        g_dims[gather_dim] *= factor;
        let g_shape = Shape::new(g_dims)?;
        let g_elems = g_shape.checked_num_elements()?;
        let l_strides = strides_for(l_dims);
        let l_dim_size = l_dims[gather_dim];

        let mut sources = Vec::with_capacity(g_elems);
        let mut g_coords = vec![0usize; g_shape.rank()];
        for g_lin in 0..g_elems {
            let mut rem = g_lin;
            for d in (0..g_shape.rank()).rev() {
                g_coords[d] = rem % g_shape.dims()[d];
                rem /= g_shape.dims()[d];
            }
            let part_idx = g_coords[gather_dim] / l_dim_size;
            let local_dim_coord = g_coords[gather_dim] % l_dim_size;
            let mut l_lin = 0usize;
            for d in 0..g_shape.rank() {
                let c = if d == gather_dim {
                    local_dim_coord
                } else {
                    g_coords[d]
                };
                l_lin += c * l_strides[d];
            }
            sources.push(Some((group[part_idx], l_lin)));
        }
        let gathered_data = gather_across_devices(local_ty.dtype, shards, &sources);
        let gathered = TensorValue::new(TensorType::new(g_shape, local_ty.dtype), gathered_data)?;
        for dev in group {
            out_shards[dev] = Some(gathered.clone());
        }
    }

    Ok(out_shards.into_iter().map(Option::unwrap).collect())
}

fn scatter_devices(
    shards: &[TensorValue],
    scatter_dim: usize,
    axes: &[String],
    mesh: &SdyMesh,
) -> Result<Vec<TensorValue>, IrError> {
    let groups = collective_partner_groups(axes, mesh)?;
    let mut out_shards: Vec<Option<TensorValue>> = vec![None; shards.len()];

    for group in groups {
        let factor = group.len();
        let in_ty = &shards[group[0]].ty;
        let in_dims = in_ty.dims();
        if in_dims[scatter_dim] % factor != 0 {
            return Err(IrError::DimensionNotDivisible {
                dim: scatter_dim,
                size: in_dims[scatter_dim],
                factor,
            });
        }
        let chunk_dim = in_dims[scatter_dim] / factor;
        let mut out_dims = in_dims.to_vec();
        out_dims[scatter_dim] = chunk_dim;
        let out_shape = Shape::new(out_dims)?;
        let out_elems = out_shape.checked_num_elements()?;
        let in_strides = strides_for(in_dims);

        for (part_idx, &dev) in group.iter().enumerate() {
            let mut indices = Vec::with_capacity(out_elems);
            let mut o_coords = vec![0usize; out_shape.rank()];
            for o_lin in 0..out_elems {
                let mut rem = o_lin;
                for d in (0..out_shape.rank()).rev() {
                    o_coords[d] = rem % out_shape.dims()[d];
                    rem /= out_shape.dims()[d];
                }
                let mut in_lin = 0usize;
                for d in 0..out_shape.rank() {
                    let c = if d == scatter_dim {
                        part_idx * chunk_dim + o_coords[d]
                    } else {
                        o_coords[d]
                    };
                    in_lin += c * in_strides[d];
                }
                indices.push(in_lin);
            }
            let data = gather_by_indices(&shards[dev].data, &indices);
            out_shards[dev] = Some(TensorValue::new(
                TensorType::new(out_shape.clone(), in_ty.dtype),
                data,
            )?);
        }
    }

    Ok(out_shards.into_iter().map(Option::unwrap).collect())
}
