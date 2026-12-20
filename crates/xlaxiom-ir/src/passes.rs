// SPDX-License-Identifier: Apache-2.0

//! Compiler passes for OpenXLA Shardy propagation/collectives, IEEE-754 safe algebraic
//! simplification, sharding-sensitive CSE, and dead-code elimination.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::error::IrError;
use crate::ir::{
    DimSharding, LiteralData, Module, OpKind, Operation, ReduceKind, SdyMesh, TensorSharding,
    TensorType, ValueId,
};
use crate::verify::verify_module;

/// Uniform interface for IR-to-IR compiler passes.
pub trait CompilerPass: core::fmt::Debug {
    /// Human-readable pass name for diagnostics and receipts.
    fn name(&self) -> &'static str;

    /// Transforms `module` and returns the resulting IR module.
    fn run(&self, module: &Module) -> Result<Module, IrError>;
}

/// Runs `passes` sequentially, verifying IR invariants before and after every pass.
pub fn run_passes(module: &Module, passes: &[&dyn CompilerPass]) -> Result<Module, IrError> {
    verify_module(module)?;
    let mut current = module.clone();
    for pass in passes {
        current = pass.run(&current)?;
        verify_module(&current)?;
    }
    Ok(current)
}

/// OpenXLA Shardy sharding propagation and SPMD collective lowering pass.
///
/// Propagates closed/open `TensorSharding` annotations across StableHLO ops until fixed point,
/// inserts `SdyReshard` where operand layouts diverge, lowers `SdyShardingConstraint`, and emits
/// `SdyAllReduce` when `DotGeneral` contracting dims or `Reduce` axes are sharded.
#[derive(Debug, Clone, Default)]
pub struct ShardyPropagationAndCollectivePass {
    omit_all_reduce_for_mutation_test: bool,
    iteration_limit: Option<usize>,
}

impl ShardyPropagationAndCollectivePass {
    /// Creates a sound [`ShardyPropagationAndCollectivePass`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Caps the default propagation budget. A partial result is never lowered.
    pub fn with_iteration_limit(limit: usize) -> Result<Self, IrError> {
        if limit == 0 {
            return Err(IrError::ZeroShardingIterations);
        }
        Ok(Self {
            iteration_limit: Some(limit),
            ..Self::default()
        })
    }

    /// Fault-injection constructor that deliberately omits `SdyAllReduce` emission.
    ///
    /// Used exclusively by mutation-sharpness negative tests to prove the fuzzer and
    /// SPMD verifier detect missing cross-device reductions.
    #[must_use]
    pub fn with_omitted_all_reduce_mutation() -> Self {
        Self {
            omit_all_reduce_for_mutation_test: true,
            ..Self::default()
        }
    }
}

impl CompilerPass for ShardyPropagationAndCollectivePass {
    fn name(&self) -> &'static str {
        "shardy-propagation-and-collective"
    }

    fn run(&self, module: &Module) -> Result<Module, IrError> {
        verify_module(module)?;
        if module.meshes.is_empty() {
            return Ok(module.clone());
        }

        let meshes: BTreeMap<&str, &SdyMesh> =
            module.meshes.iter().map(|m| (m.name.as_str(), m)).collect();
        let default_mesh = module.meshes[0].name.clone();

        let mut types: BTreeMap<ValueId, TensorType> = BTreeMap::new();
        let mut working: BTreeMap<ValueId, TensorSharding> = BTreeMap::new();
        let mut is_input: BTreeSet<ValueId> = BTreeSet::new();

        for arg in &module.inputs {
            types.insert(arg.id, arg.ty.clone());
            is_input.insert(arg.id);
            let sh = arg
                .sharding
                .clone()
                .unwrap_or_else(|| TensorSharding::replicated(&default_mesh, arg.ty.rank()));
            working.insert(arg.id, closed_sharding(&sh));
        }

        for op in &module.ops {
            types.insert(op.result, op.ty.clone());
            let sh = match &op.op {
                OpKind::SdyShardingConstraint { sharding, .. }
                | OpKind::SdyReshard { sharding, .. } => sharding.clone(),
                _ => op
                    .sharding
                    .clone()
                    .unwrap_or_else(|| TensorSharding::open(&default_mesh, op.ty.rank())),
            };
            working.insert(op.result, sh);
        }

        // Step 1: Fixed-point bidirectional sharding propagation across operations.
        let mut prop_ctx = PropCtx {
            types: &types,
            meshes: &meshes,
            is_input: &is_input,
            working: &mut working,
        };
        let budget = module.ops.len().saturating_add(2);
        let max_iters = self
            .iteration_limit
            .map_or(budget, |limit| limit.min(budget));
        for iteration in 1..=max_iters {
            let mut changed = false;
            for op in &module.ops {
                changed |= propagate_one_op(op, &mut prop_ctx);
            }
            if !changed {
                break;
            }
            if iteration == max_iters {
                return Err(IrError::ShardingDidNotConverge(max_iters));
            }
        }

        // Step 2: Materialize closed target shardings on operations and emit collectives/reshards.
        let mut new_ops = Vec::with_capacity(module.ops.len() * 2);
        // At most two operand reshards, one operation, a collective and an output reshard.
        let last = module
            .inputs
            .iter()
            .map(|arg| arg.id.0)
            .chain(module.ops.iter().map(|op| op.result.0))
            .max()
            .unwrap_or(0);
        let mut next_id = last.checked_add(1).ok_or(IrError::ValueIdOverflow)?;
        if module.ops.len() > (usize::MAX - next_id) / 5 {
            return Err(IrError::ValueIdOverflow);
        }
        let mut remap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        let mut runtime_sharding: BTreeMap<ValueId, TensorSharding> = BTreeMap::new();

        for arg in &module.inputs {
            remap.insert(arg.id, arg.id);
            let sh = working[&arg.id].clone();
            runtime_sharding.insert(arg.id, sh);
        }

        let mut alloc_id = || -> ValueId {
            let id = ValueId(next_id);
            next_id += 1;
            id
        };

        for op in &module.ops {
            let out_target = closed_sharding(&working[&op.result]);
            let mesh_name = out_target.mesh_name.as_str();
            let mesh = meshes[mesh_name];

            match &op.op {
                OpKind::Constant { value } => {
                    let res = alloc_id();
                    let mut clean_s = out_target.clone();
                    clean_s.unreduced_axes.clear();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::Constant {
                            value: value.clone(),
                        },
                        ty: op.ty.clone(),
                        sharding: Some(clean_s.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, clean_s);
                    remap.insert(op.result, res);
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
                    let mut aligned_target = out_target.clone();
                    aligned_target.unreduced_axes.clear();
                    let in_mapped = remap[input];
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &aligned_target,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let res = alloc_id();
                    let new_op = op.op.remap_operands(|_| in_ready);
                    new_ops.push(Operation {
                        result: res,
                        op: new_op,
                        ty: op.ty.clone(),
                        sharding: Some(aligned_target.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, aligned_target);
                    remap.insert(op.result, res);
                }
                OpKind::Add { lhs, rhs }
                | OpKind::Subtract { lhs, rhs }
                | OpKind::Multiply { lhs, rhs }
                | OpKind::Divide { lhs, rhs }
                | OpKind::Maximum { lhs, rhs }
                | OpKind::Minimum { lhs, rhs } => {
                    let mut aligned_target = out_target.clone();
                    aligned_target.unreduced_axes.clear();
                    let lhs_ready = ensure_sharding(
                        remap[lhs],
                        &aligned_target,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let rhs_ready = ensure_sharding(
                        remap[rhs],
                        &aligned_target,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let res = alloc_id();
                    let new_op = match &op.op {
                        OpKind::Add { .. } => OpKind::Add {
                            lhs: lhs_ready,
                            rhs: rhs_ready,
                        },
                        OpKind::Subtract { .. } => OpKind::Subtract {
                            lhs: lhs_ready,
                            rhs: rhs_ready,
                        },
                        OpKind::Multiply { .. } => OpKind::Multiply {
                            lhs: lhs_ready,
                            rhs: rhs_ready,
                        },
                        OpKind::Divide { .. } => OpKind::Divide {
                            lhs: lhs_ready,
                            rhs: rhs_ready,
                        },
                        OpKind::Maximum { .. } => OpKind::Maximum {
                            lhs: lhs_ready,
                            rhs: rhs_ready,
                        },
                        OpKind::Minimum { .. } => OpKind::Minimum {
                            lhs: lhs_ready,
                            rhs: rhs_ready,
                        },
                        _ => unreachable!(),
                    };
                    new_ops.push(Operation {
                        result: res,
                        op: new_op,
                        ty: op.ty.clone(),
                        sharding: Some(aligned_target.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, aligned_target);
                    remap.insert(op.result, res);
                }
                OpKind::BroadcastInDim {
                    input,
                    broadcast_dimensions,
                } => {
                    let in_mapped = remap[input];
                    let in_ty = &types[&in_mapped];
                    let mut expected_in = TensorSharding::replicated(mesh_name, in_ty.rank());
                    for (in_d, &out_d) in broadcast_dimensions.iter().enumerate() {
                        if in_ty.dims()[in_d] == op.ty.dims()[out_d] {
                            expected_in.dim_shardings[in_d] =
                                out_target.dim_shardings[out_d].clone();
                        }
                    }
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &expected_in,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let mut clean_out = out_target.clone();
                    clean_out.unreduced_axes.clear();
                    let res = alloc_id();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::BroadcastInDim {
                            input: in_ready,
                            broadcast_dimensions: broadcast_dimensions.clone(),
                        },
                        ty: op.ty.clone(),
                        sharding: Some(clean_out.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, clean_out);
                    remap.insert(op.result, res);
                }
                OpKind::Reshape { input } => {
                    let in_mapped = remap[input];
                    let in_ty = &types[&in_mapped];
                    let rep_in = TensorSharding::replicated(mesh_name, in_ty.rank());
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &rep_in,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let rep_out = TensorSharding::replicated(mesh_name, op.ty.rank());
                    let res = alloc_id();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::Reshape { input: in_ready },
                        ty: op.ty.clone(),
                        sharding: Some(rep_out.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, rep_out);

                    let mut clean_out = out_target.clone();
                    clean_out.unreduced_axes.clear();
                    let final_id = ensure_sharding(
                        res,
                        &clean_out,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    remap.insert(op.result, final_id);
                }
                OpKind::Transpose { input, permutation } => {
                    let in_mapped = remap[input];
                    let in_ty = &types[&in_mapped];
                    let mut expected_in = TensorSharding::replicated(mesh_name, in_ty.rank());
                    for (out_d, &in_d) in permutation.iter().enumerate() {
                        expected_in.dim_shardings[in_d] = out_target.dim_shardings[out_d].clone();
                    }
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &expected_in,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let mut clean_out = out_target.clone();
                    clean_out.unreduced_axes.clear();
                    let res = alloc_id();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::Transpose {
                            input: in_ready,
                            permutation: permutation.clone(),
                        },
                        ty: op.ty.clone(),
                        sharding: Some(clean_out.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, clean_out);
                    remap.insert(op.result, res);
                }
                OpKind::Reduce {
                    input,
                    dimensions,
                    kind,
                } => {
                    let in_mapped = remap[input];
                    let in_ty = types[&in_mapped].clone();
                    let in_s = runtime_sharding[&in_mapped].clone();

                    // Ensure surviving dimensions carry valid shardings and keep reduced-dim shardings
                    // so reduction exercises AllReduce when reduced dimensions are sharded.
                    let reduced_set: BTreeSet<usize> = dimensions.iter().copied().collect();
                    let mut expected_in = TensorSharding::replicated(mesh_name, in_ty.rank());
                    let mut reduced_mesh_axes = Vec::new();
                    let mut out_idx = 0usize;
                    let mut used = BTreeSet::new();
                    for (d, dim) in expected_in.dim_shardings.iter_mut().enumerate() {
                        if !reduced_set.contains(&d) {
                            let ds = out_target.dim_shardings[out_idx].clone();
                            for ax in &ds.axes {
                                used.insert(ax.clone());
                            }
                            *dim = ds;
                            out_idx += 1;
                        }
                    }
                    for d in 0..in_ty.rank() {
                        if reduced_set.contains(&d) {
                            let mut kept_axes = Vec::new();
                            let mut factor = 1usize;
                            for ax in &in_s.dim_shardings[d].axes {
                                if let Some(sz) = mesh.axis_size(ax) {
                                    if !used.contains(ax) && in_ty.dims()[d] % (factor * sz) == 0 {
                                        factor *= sz;
                                        used.insert(ax.clone());
                                        kept_axes.push(ax.clone());
                                        reduced_mesh_axes.push(ax.clone());
                                    }
                                }
                            }
                            expected_in.dim_shardings[d] = DimSharding::closed(kept_axes);
                        }
                    }

                    let in_ready = ensure_sharding(
                        in_mapped,
                        &expected_in,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );

                    let mut partial_out = out_target.clone();
                    if !self.omit_all_reduce_for_mutation_test {
                        partial_out.unreduced_axes = reduced_mesh_axes.clone();
                    }

                    let red_id = alloc_id();
                    new_ops.push(Operation {
                        result: red_id,
                        op: OpKind::Reduce {
                            input: in_ready,
                            dimensions: dimensions.clone(),
                            kind: *kind,
                        },
                        ty: op.ty.clone(),
                        sharding: Some(partial_out.clone()),
                    });
                    types.insert(red_id, op.ty.clone());
                    runtime_sharding.insert(red_id, partial_out);

                    let final_id = if !reduced_mesh_axes.is_empty()
                        && !self.omit_all_reduce_for_mutation_test
                    {
                        let ar_id = alloc_id();
                        let mut ar_sharding = out_target.clone();
                        ar_sharding.unreduced_axes.clear();
                        new_ops.push(Operation {
                            result: ar_id,
                            op: OpKind::SdyAllReduce {
                                input: red_id,
                                axes: reduced_mesh_axes,
                                kind: *kind,
                            },
                            ty: op.ty.clone(),
                            sharding: Some(ar_sharding.clone()),
                        });
                        types.insert(ar_id, op.ty.clone());
                        runtime_sharding.insert(ar_id, ar_sharding);
                        ar_id
                    } else {
                        red_id
                    };
                    remap.insert(op.result, final_id);
                }
                OpKind::DotGeneral {
                    lhs,
                    rhs,
                    lhs_batching_dims,
                    rhs_batching_dims,
                    lhs_contracting_dims,
                    rhs_contracting_dims,
                } => {
                    let l_mapped = remap[lhs];
                    let r_mapped = remap[rhs];
                    let l_ty = types[&l_mapped].clone();
                    let r_ty = types[&r_mapped].clone();
                    let ls = runtime_sharding[&l_mapped].clone();
                    let rs = runtime_sharding[&r_mapped].clone();

                    let mut expected_l = TensorSharding::replicated(mesh_name, l_ty.rank());
                    let mut expected_r = TensorSharding::replicated(mesh_name, r_ty.rank());

                    let mut used_out = BTreeSet::new();
                    let mut out_pos = 0usize;
                    for (&lb, &rb) in lhs_batching_dims.iter().zip(rhs_batching_dims) {
                        let ds = out_target.dim_shardings[out_pos].clone();
                        for ax in &ds.axes {
                            used_out.insert(ax.clone());
                        }
                        expected_l.dim_shardings[lb] = ds.clone();
                        expected_r.dim_shardings[rb] = ds;
                        out_pos += 1;
                    }

                    let l_special: BTreeSet<usize> = lhs_batching_dims
                        .iter()
                        .chain(lhs_contracting_dims.iter())
                        .copied()
                        .collect();
                    let r_special: BTreeSet<usize> = rhs_batching_dims
                        .iter()
                        .chain(rhs_contracting_dims.iter())
                        .copied()
                        .collect();

                    let mut used_l = used_out.clone();
                    for (ld, dim) in expected_l.dim_shardings.iter_mut().enumerate() {
                        if !l_special.contains(&ld) {
                            let ds = out_target.dim_shardings[out_pos].clone();
                            for ax in &ds.axes {
                                used_out.insert(ax.clone());
                                used_l.insert(ax.clone());
                            }
                            *dim = ds;
                            out_pos += 1;
                        }
                    }

                    let mut used_r = used_out.clone();
                    for (rd, dim) in expected_r.dim_shardings.iter_mut().enumerate() {
                        if !r_special.contains(&rd) {
                            let ds = out_target.dim_shardings[out_pos].clone();
                            for ax in &ds.axes {
                                used_out.insert(ax.clone());
                                used_r.insert(ax.clone());
                            }
                            *dim = ds;
                            out_pos += 1;
                        }
                    }

                    // Preserve compatible contracting-dim shardings to emit SdyAllReduce.
                    let mut k_axes_all = Vec::new();
                    let mut used_k = used_out.clone();
                    for (&lc, &rc) in lhs_contracting_dims.iter().zip(rhs_contracting_dims) {
                        let candidate_axes: Vec<String> = if !ls.dim_shardings[lc].axes.is_empty() {
                            ls.dim_shardings[lc].axes.clone()
                        } else {
                            rs.dim_shardings[rc].axes.clone()
                        };
                        let mut k_axes = Vec::new();
                        let mut factor = 1usize;
                        for ax in candidate_axes {
                            if let Some(sz) = mesh.axis_size(&ax) {
                                if !used_k.contains(&ax)
                                    && !used_l.contains(&ax)
                                    && !used_r.contains(&ax)
                                    && l_ty.dims()[lc] % (factor * sz) == 0
                                    && r_ty.dims()[rc] % (factor * sz) == 0
                                {
                                    factor *= sz;
                                    used_k.insert(ax.clone());
                                    used_l.insert(ax.clone());
                                    used_r.insert(ax.clone());
                                    k_axes.push(ax.clone());
                                    k_axes_all.push(ax);
                                }
                            }
                        }
                        expected_l.dim_shardings[lc] = DimSharding::closed(k_axes.clone());
                        expected_r.dim_shardings[rc] = DimSharding::closed(k_axes);
                    }

                    let l_ready = ensure_sharding(
                        l_mapped,
                        &expected_l,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let r_ready = ensure_sharding(
                        r_mapped,
                        &expected_r,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );

                    let mut dot_sharding = out_target.clone();
                    if !self.omit_all_reduce_for_mutation_test {
                        dot_sharding.unreduced_axes = k_axes_all.clone();
                    }
                    let dot_id = alloc_id();
                    new_ops.push(Operation {
                        result: dot_id,
                        op: OpKind::DotGeneral {
                            lhs: l_ready,
                            rhs: r_ready,
                            lhs_batching_dims: lhs_batching_dims.clone(),
                            rhs_batching_dims: rhs_batching_dims.clone(),
                            lhs_contracting_dims: lhs_contracting_dims.clone(),
                            rhs_contracting_dims: rhs_contracting_dims.clone(),
                        },
                        ty: op.ty.clone(),
                        sharding: Some(dot_sharding.clone()),
                    });
                    types.insert(dot_id, op.ty.clone());
                    runtime_sharding.insert(dot_id, dot_sharding);

                    let final_id =
                        if !k_axes_all.is_empty() && !self.omit_all_reduce_for_mutation_test {
                            let ar_id = alloc_id();
                            let mut ar_sharding = out_target.clone();
                            ar_sharding.unreduced_axes.clear();
                            new_ops.push(Operation {
                                result: ar_id,
                                op: OpKind::SdyAllReduce {
                                    input: dot_id,
                                    axes: k_axes_all,
                                    kind: ReduceKind::Add,
                                },
                                ty: op.ty.clone(),
                                sharding: Some(ar_sharding.clone()),
                            });
                            types.insert(ar_id, op.ty.clone());
                            runtime_sharding.insert(ar_id, ar_sharding);
                            ar_id
                        } else {
                            dot_id
                        };
                    remap.insert(op.result, final_id);
                }
                OpKind::SdyShardingConstraint { input, sharding }
                | OpKind::SdyReshard { input, sharding } => {
                    let in_mapped = remap[input];
                    let target_closed = closed_sharding(sharding);
                    let aligned = ensure_sharding(
                        in_mapped,
                        &target_closed,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    remap.insert(op.result, aligned);
                }
                OpKind::SdyAllReduce { input, axes, kind } => {
                    let in_mapped = remap[input];
                    let in_s = runtime_sharding[&in_mapped].clone();
                    let mut pre_s = out_target.clone();
                    pre_s.unreduced_axes = in_s.unreduced_axes.clone();
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &pre_s,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let mut post_s = out_target.clone();
                    post_s.unreduced_axes = pre_s
                        .unreduced_axes
                        .iter()
                        .filter(|ax| !axes.contains(ax))
                        .cloned()
                        .collect();
                    let res = alloc_id();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::SdyAllReduce {
                            input: in_ready,
                            axes: axes.clone(),
                            kind: *kind,
                        },
                        ty: op.ty.clone(),
                        sharding: Some(post_s.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, post_s);
                    remap.insert(op.result, res);
                }
                OpKind::SdyAllGather {
                    input,
                    gather_dim,
                    axes,
                } => {
                    let in_mapped = remap[input];
                    let in_s = runtime_sharding[&in_mapped].clone();
                    let mut pre_s = out_target.clone();
                    pre_s.unreduced_axes = in_s.unreduced_axes.clone();
                    pre_s.dim_shardings[*gather_dim]
                        .axes
                        .extend(axes.iter().cloned());
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &pre_s,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let res = alloc_id();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::SdyAllGather {
                            input: in_ready,
                            gather_dim: *gather_dim,
                            axes: axes.clone(),
                        },
                        ty: op.ty.clone(),
                        sharding: Some(out_target.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, out_target);
                    remap.insert(op.result, res);
                }
                OpKind::SdyReduceScatter {
                    input,
                    scatter_dim,
                    axes,
                    kind,
                } => {
                    let in_mapped = remap[input];
                    let in_s = runtime_sharding[&in_mapped].clone();
                    let mut pre_s = out_target.clone();
                    let cur_len = pre_s.dim_shardings[*scatter_dim].axes.len();
                    if cur_len >= axes.len()
                        && pre_s.dim_shardings[*scatter_dim].axes.ends_with(axes)
                    {
                        pre_s.dim_shardings[*scatter_dim]
                            .axes
                            .truncate(cur_len - axes.len());
                    }
                    pre_s.unreduced_axes = in_s.unreduced_axes.clone();
                    let in_ready = ensure_sharding(
                        in_mapped,
                        &pre_s,
                        &mut new_ops,
                        &mut alloc_id,
                        &mut runtime_sharding,
                        &mut types,
                    );
                    let mut post_s = out_target.clone();
                    post_s.unreduced_axes = pre_s
                        .unreduced_axes
                        .iter()
                        .filter(|ax| !axes.contains(ax))
                        .cloned()
                        .collect();
                    let res = alloc_id();
                    new_ops.push(Operation {
                        result: res,
                        op: OpKind::SdyReduceScatter {
                            input: in_ready,
                            scatter_dim: *scatter_dim,
                            axes: axes.clone(),
                            kind: *kind,
                        },
                        ty: op.ty.clone(),
                        sharding: Some(post_s.clone()),
                    });
                    types.insert(res, op.ty.clone());
                    runtime_sharding.insert(res, post_s);
                    remap.insert(op.result, res);
                }
            }
        }

        let new_outputs = module.outputs.iter().map(|id| remap[id]).collect();
        Ok(Module {
            name: module.name.clone(),
            meshes: module.meshes.clone(),
            inputs: module.inputs.clone(),
            ops: new_ops,
            outputs: new_outputs,
        })
    }
}

fn closed_sharding(s: &TensorSharding) -> TensorSharding {
    TensorSharding {
        mesh_name: s.mesh_name.clone(),
        dim_shardings: s
            .dim_shardings
            .iter()
            .map(|d| DimSharding::closed(d.axes.clone()))
            .collect(),
        replicated_axes: s.replicated_axes.clone(),
        unreduced_axes: s.unreduced_axes.clone(),
    }
}

fn ensure_sharding(
    val: ValueId,
    target: &TensorSharding,
    new_ops: &mut Vec<Operation>,
    alloc_id: &mut impl FnMut() -> ValueId,
    runtime_sharding: &mut BTreeMap<ValueId, TensorSharding>,
    types: &mut BTreeMap<ValueId, TensorType>,
) -> ValueId {
    if let Some(current) = runtime_sharding.get(&val) {
        if current == target {
            return val;
        }
    }
    let res = alloc_id();
    let ty = types[&val].clone();
    new_ops.push(Operation {
        result: res,
        op: OpKind::SdyReshard {
            input: val,
            sharding: target.clone(),
        },
        ty: ty.clone(),
        sharding: Some(target.clone()),
    });
    types.insert(res, ty);
    runtime_sharding.insert(res, target.clone());
    res
}

struct PropCtx<'a> {
    types: &'a BTreeMap<ValueId, TensorType>,
    meshes: &'a BTreeMap<&'a str, &'a SdyMesh>,
    is_input: &'a BTreeSet<ValueId>,
    working: &'a mut BTreeMap<ValueId, TensorSharding>,
}

fn try_propagate_dim(
    target_id: ValueId,
    target_dim: usize,
    src_dim_sharding: &DimSharding,
    src_mesh: &str,
    ctx: &mut PropCtx<'_>,
) -> bool {
    if ctx.is_input.contains(&target_id) || src_dim_sharding.axes.is_empty() {
        return false;
    }
    let Some(cur) = ctx.working.get(&target_id) else {
        return false;
    };
    if cur.mesh_name != src_mesh {
        return false;
    }
    if cur.dim_shardings[target_dim].is_closed || !cur.dim_shardings[target_dim].axes.is_empty() {
        return false;
    }
    let mesh = ctx.meshes[cur.mesh_name.as_str()];
    let used = cur.used_axes();
    let dim_size = ctx.types[&target_id].dims()[target_dim];
    let mut accepted = Vec::new();
    let mut factor = 1usize;
    for ax in &src_dim_sharding.axes {
        if let Some(sz) = mesh.axis_size(ax) {
            if !used.contains(ax) && dim_size % (factor * sz) == 0 {
                factor *= sz;
                accepted.push(ax.clone());
            } else {
                break;
            }
        }
    }
    if accepted.is_empty() {
        return false;
    }
    if let Some(entry) = ctx.working.get_mut(&target_id) {
        entry.dim_shardings[target_dim].axes = accepted;
    }
    true
}

fn propagate_pair(
    a: ValueId,
    a_dim: usize,
    b: ValueId,
    b_dim: usize,
    ctx: &mut PropCtx<'_>,
) -> bool {
    let a_sh = ctx.working[&a].dim_shardings[a_dim].clone();
    let a_mesh = ctx.working[&a].mesh_name.clone();
    let mut changed = try_propagate_dim(b, b_dim, &a_sh, &a_mesh, ctx);

    let b_sh = ctx.working[&b].dim_shardings[b_dim].clone();
    let b_mesh = ctx.working[&b].mesh_name.clone();
    changed |= try_propagate_dim(a, a_dim, &b_sh, &b_mesh, ctx);
    changed
}

fn propagate_one_op(op: &Operation, ctx: &mut PropCtx<'_>) -> bool {
    let mut changed = false;
    match &op.op {
        OpKind::Abs { input }
        | OpKind::Negate { input }
        | OpKind::Sqrt { input }
        | OpKind::Exponential { input }
        | OpKind::Log { input }
        | OpKind::Sine { input }
        | OpKind::Cosine { input }
        | OpKind::Tanh { input }
        | OpKind::Convert { input }
        | OpKind::SdyShardingConstraint { input, .. } => {
            let rank = op.ty.rank();
            for d in 0..rank {
                changed |= propagate_pair(*input, d, op.result, d, ctx);
            }
        }
        OpKind::Add { lhs, rhs }
        | OpKind::Subtract { lhs, rhs }
        | OpKind::Multiply { lhs, rhs }
        | OpKind::Divide { lhs, rhs }
        | OpKind::Maximum { lhs, rhs }
        | OpKind::Minimum { lhs, rhs } => {
            let rank = op.ty.rank();
            for d in 0..rank {
                changed |= propagate_pair(*lhs, d, op.result, d, ctx);
                changed |= propagate_pair(*rhs, d, op.result, d, ctx);
                changed |= propagate_pair(*lhs, d, *rhs, d, ctx);
            }
        }
        OpKind::Transpose { input, permutation } => {
            for (out_d, &in_d) in permutation.iter().enumerate() {
                changed |= propagate_pair(*input, in_d, op.result, out_d, ctx);
            }
        }
        OpKind::BroadcastInDim {
            input,
            broadcast_dimensions,
        } => {
            let in_ty = &ctx.types[input];
            for (in_d, &out_d) in broadcast_dimensions.iter().enumerate() {
                if in_ty.dims()[in_d] == op.ty.dims()[out_d] {
                    changed |= propagate_pair(*input, in_d, op.result, out_d, ctx);
                }
            }
        }
        OpKind::Reduce {
            input, dimensions, ..
        } => {
            let in_rank = ctx.types[input].rank();
            let mut out_d = 0usize;
            for in_d in 0..in_rank {
                if !dimensions.contains(&in_d) {
                    changed |= propagate_pair(*input, in_d, op.result, out_d, ctx);
                    out_d += 1;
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
            let mut out_d = 0usize;
            for (&lb, &rb) in lhs_batching_dims.iter().zip(rhs_batching_dims) {
                changed |= propagate_pair(*lhs, lb, op.result, out_d, ctx);
                changed |= propagate_pair(*rhs, rb, op.result, out_d, ctx);
                changed |= propagate_pair(*lhs, lb, *rhs, rb, ctx);
                out_d += 1;
            }
            for ld in 0..ctx.types[lhs].rank() {
                if !lhs_batching_dims.contains(&ld) && !lhs_contracting_dims.contains(&ld) {
                    changed |= propagate_pair(*lhs, ld, op.result, out_d, ctx);
                    out_d += 1;
                }
            }
            for rd in 0..ctx.types[rhs].rank() {
                if !rhs_batching_dims.contains(&rd) && !rhs_contracting_dims.contains(&rd) {
                    changed |= propagate_pair(*rhs, rd, op.result, out_d, ctx);
                    out_d += 1;
                }
            }
            for (&lc, &rc) in lhs_contracting_dims.iter().zip(rhs_contracting_dims) {
                changed |= propagate_pair(*lhs, lc, *rhs, rc, ctx);
            }
        }
        OpKind::SdyAllReduce { input, .. } => {
            let rank = op.ty.rank();
            for d in 0..rank {
                changed |= propagate_pair(*input, d, op.result, d, ctx);
            }
        }
        OpKind::Constant { .. }
        | OpKind::Reshape { .. }
        | OpKind::SdyReshard { .. }
        | OpKind::SdyAllGather { .. }
        | OpKind::SdyReduceScatter { .. } => {}
    }
    changed
}

/// Bit-exact IEEE-754 algebraic simplification pass.
///
/// Strictly preserves `-0.0`, `NaN`, and subnormals:
/// - **Permitted**: `x + (-0.0) -> x`, `x - (+0.0) -> x`, `x * 1.0 -> x`, `x / 1.0 -> x`,
///   `negate(negate(x)) -> x`, `abs(abs(x)) -> abs(x)`, `max(x, x) -> x`, `min(x, x) -> x`,
///   identity `transpose`/`reshape`/`broadcast_in_dim`/`convert`, and integer `x + 0 -> x`,
///   `x - 0 -> x`, `x * 1 -> x`, `x / 1 -> x`.
/// - **Refused**: `x + (+0.0) -> x` (breaks `-0.0`), `x * 0.0 -> 0.0` (breaks `NaN`, `Inf`,
///   and signed zero), `x - x -> 0.0`, `x / x -> 1.0`, and `x - (-0.0) -> x`.
#[derive(Debug, Clone, Default)]
pub struct Ieee754SafeAlgebraicSimplifyPass;

impl Ieee754SafeAlgebraicSimplifyPass {
    /// Creates a new [`Ieee754SafeAlgebraicSimplifyPass`].
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl CompilerPass for Ieee754SafeAlgebraicSimplifyPass {
    fn name(&self) -> &'static str {
        "ieee754-safe-algebraic-simplify"
    }

    fn run(&self, module: &Module) -> Result<Module, IrError> {
        run_algebraic_simplify(module, false)
    }
}

/// Fault-injection pass implementing unsound fast-math (`x + +0.0 -> x`, `x * 0.0 -> 0.0`).
///
/// Used exclusively by differential fuzzer mutation-sharpness negative checks to verify
/// `-0.0 + +0.0 -> -0.0` and `NaN * 0.0 -> 0.0` bugs are caught and delta-minimized.
#[derive(Debug, Clone, Default)]
pub struct UnsafeFastMathMutationPass;

impl UnsafeFastMathMutationPass {
    /// Creates an unsound fast-math mutation pass for negative testing.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl CompilerPass for UnsafeFastMathMutationPass {
    fn name(&self) -> &'static str {
        "unsafe-fast-math-mutation"
    }

    fn run(&self, module: &Module) -> Result<Module, IrError> {
        run_algebraic_simplify(module, true)
    }
}

fn run_algebraic_simplify(
    module: &Module,
    allow_unsafe_fast_math: bool,
) -> Result<Module, IrError> {
    verify_module(module)?;

    let mut remap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut types: BTreeMap<ValueId, TensorType> = BTreeMap::new();
    let mut shardings: BTreeMap<ValueId, Option<TensorSharding>> = BTreeMap::new();
    let mut consts: BTreeMap<ValueId, LiteralData> = BTreeMap::new();
    let mut emitted_ops: BTreeMap<ValueId, OpKind> = BTreeMap::new();

    for arg in &module.inputs {
        remap.insert(arg.id, arg.id);
        types.insert(arg.id, arg.ty.clone());
        shardings.insert(arg.id, arg.sharding.clone());
    }

    let mut new_ops = Vec::with_capacity(module.ops.len());
    for op in &module.ops {
        let mapped_op = op.op.remap_operands(|id| remap[&id]);
        let same_sharding = |candidate: ValueId| -> bool {
            shardings.get(&candidate).and_then(|s| s.as_ref()) == op.sharding.as_ref()
        };

        let simplified_to: Option<ValueId> = match &mapped_op {
            OpKind::Add { lhs, rhs } => {
                let l_lit = consts.get(lhs);
                let r_lit = consts.get(rhs);
                if (r_lit.is_some_and(LiteralData::is_splat_neg_zero)
                    || r_lit.is_some_and(LiteralData::is_splat_int_zero)
                    || (allow_unsafe_fast_math
                        && r_lit.is_some_and(LiteralData::is_splat_pos_zero)))
                    && same_sharding(*lhs)
                {
                    Some(*lhs)
                } else if (l_lit.is_some_and(LiteralData::is_splat_neg_zero)
                    || l_lit.is_some_and(LiteralData::is_splat_int_zero)
                    || (allow_unsafe_fast_math
                        && l_lit.is_some_and(LiteralData::is_splat_pos_zero)))
                    && same_sharding(*rhs)
                {
                    Some(*rhs)
                } else {
                    None
                }
            }
            OpKind::Subtract { lhs, rhs } => {
                let r_lit = consts.get(rhs);
                if (r_lit.is_some_and(LiteralData::is_splat_pos_zero)
                    || r_lit.is_some_and(LiteralData::is_splat_int_zero))
                    && same_sharding(*lhs)
                {
                    Some(*lhs)
                } else {
                    None
                }
            }
            OpKind::Multiply { lhs, rhs } => {
                let l_lit = consts.get(lhs);
                let r_lit = consts.get(rhs);
                if r_lit.is_some_and(LiteralData::is_splat_one) && same_sharding(*lhs) {
                    Some(*lhs)
                } else if (l_lit.is_some_and(LiteralData::is_splat_one)
                    || (allow_unsafe_fast_math
                        && (r_lit.is_some_and(LiteralData::is_splat_pos_zero)
                            || r_lit.is_some_and(LiteralData::is_splat_neg_zero))))
                    && same_sharding(*rhs)
                {
                    Some(*rhs)
                } else if allow_unsafe_fast_math
                    && (l_lit.is_some_and(LiteralData::is_splat_pos_zero)
                        || l_lit.is_some_and(LiteralData::is_splat_neg_zero))
                    && same_sharding(*lhs)
                {
                    Some(*lhs)
                } else {
                    None
                }
            }
            OpKind::Divide { lhs, rhs } => {
                let r_lit = consts.get(rhs);
                if r_lit.is_some_and(LiteralData::is_splat_one) && same_sharding(*lhs) {
                    Some(*lhs)
                } else {
                    None
                }
            }
            OpKind::Negate { input } => match emitted_ops.get(input) {
                Some(OpKind::Negate { input: inner })
                    if same_sharding(*inner) && same_sharding(*input) =>
                {
                    Some(*inner)
                }
                _ => None,
            },
            OpKind::Abs { input } => match emitted_ops.get(input) {
                Some(OpKind::Abs { .. }) if same_sharding(*input) => Some(*input),
                _ => None,
            },
            OpKind::Maximum { lhs, rhs } | OpKind::Minimum { lhs, rhs } => {
                if lhs == rhs && same_sharding(*lhs) {
                    Some(*lhs)
                } else {
                    None
                }
            }
            OpKind::Transpose { input, permutation } => {
                let is_identity = permutation.iter().enumerate().all(|(i, &p)| i == p);
                if is_identity && same_sharding(*input) {
                    Some(*input)
                } else {
                    None
                }
            }
            OpKind::Reshape { input }
            | OpKind::BroadcastInDim { input, .. }
            | OpKind::Convert { input } => {
                if types.get(input) == Some(&op.ty) && same_sharding(*input) {
                    Some(*input)
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(target_id) = simplified_to {
            remap.insert(op.result, target_id);
            continue;
        }

        if let OpKind::Constant { value } = &mapped_op {
            consts.insert(op.result, value.clone());
        }
        types.insert(op.result, op.ty.clone());
        shardings.insert(op.result, op.sharding.clone());
        emitted_ops.insert(op.result, mapped_op.clone());
        remap.insert(op.result, op.result);
        new_ops.push(Operation {
            result: op.result,
            op: mapped_op,
            ty: op.ty.clone(),
            sharding: op.sharding.clone(),
        });
    }

    let new_outputs = module.outputs.iter().map(|id| remap[id]).collect();
    Ok(Module {
        name: module.name.clone(),
        meshes: module.meshes.clone(),
        inputs: module.inputs.clone(),
        ops: new_ops,
        outputs: new_outputs,
    })
}

/// Sharding-sensitive Common Subexpression Elimination pass.
///
/// Deduplicates operations ONLY when opcode, remapped operands, [`TensorType`], AND
/// OpenXLA Shardy [`TensorSharding`] match identically. Two structurally identical ops with
/// distinct shardings are preserved as separate SSA values.
#[derive(Debug, Clone, Default)]
pub struct CommonSubexpressionEliminationPass;

impl CommonSubexpressionEliminationPass {
    /// Creates a new [`CommonSubexpressionEliminationPass`].
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl CompilerPass for CommonSubexpressionEliminationPass {
    fn name(&self) -> &'static str {
        "sharding-sensitive-cse"
    }

    fn run(&self, module: &Module) -> Result<Module, IrError> {
        verify_module(module)?;
        let mut remap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for arg in &module.inputs {
            remap.insert(arg.id, arg.id);
        }

        let mut seen: HashMap<(OpKind, TensorType, Option<TensorSharding>), ValueId> =
            HashMap::new();
        let mut new_ops = Vec::with_capacity(module.ops.len());

        for op in &module.ops {
            let remapped_op = op.op.remap_operands(|id| remap[&id]);
            let key = (remapped_op.clone(), op.ty.clone(), op.sharding.clone());
            if let Some(&existing) = seen.get(&key) {
                remap.insert(op.result, existing);
            } else {
                seen.insert(key, op.result);
                remap.insert(op.result, op.result);
                new_ops.push(Operation {
                    result: op.result,
                    op: remapped_op,
                    ty: op.ty.clone(),
                    sharding: op.sharding.clone(),
                });
            }
        }

        let new_outputs = module.outputs.iter().map(|id| remap[id]).collect();
        Ok(Module {
            name: module.name.clone(),
            meshes: module.meshes.clone(),
            inputs: module.inputs.clone(),
            ops: new_ops,
            outputs: new_outputs,
        })
    }
}

/// Dead-Code Elimination pass pruning all operations unreachable from `module.outputs`.
#[derive(Debug, Clone, Default)]
pub struct DeadCodeEliminationPass;

impl DeadCodeEliminationPass {
    /// Creates a new [`DeadCodeEliminationPass`].
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl CompilerPass for DeadCodeEliminationPass {
    fn name(&self) -> &'static str {
        "dead-code-elimination"
    }

    fn run(&self, module: &Module) -> Result<Module, IrError> {
        verify_module(module)?;
        let op_by_id: BTreeMap<ValueId, &Operation> =
            module.ops.iter().map(|op| (op.result, op)).collect();

        let mut live: BTreeSet<ValueId> = BTreeSet::new();
        let mut worklist: Vec<ValueId> = module.outputs.clone();
        while let Some(id) = worklist.pop() {
            if !live.insert(id) {
                continue;
            }
            if let Some(op) = op_by_id.get(&id) {
                worklist.extend(op.op.operands());
            }
        }

        let new_ops: Vec<Operation> = module
            .ops
            .iter()
            .filter(|op| live.contains(&op.result))
            .cloned()
            .collect();

        Ok(Module {
            name: module.name.clone(),
            meshes: module.meshes.clone(),
            inputs: module.inputs.clone(),
            ops: new_ops,
            outputs: module.outputs.clone(),
        })
    }
}
