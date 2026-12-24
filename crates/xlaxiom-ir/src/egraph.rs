// SPDX-License-Identifier: Apache-2.0

//! Deterministic E-Graph equality saturation and cost-guided Shardy ICI / FLOP minimizer.
//!
//! Features:
//! - `#![forbid(unsafe_code)]`, zero third-party dependencies, 100% deterministic `BTreeMap`/`BTreeSet`
//!   congruence closure and union-find with lowest-ID canonical representative selection.
//! - Sound IEEE-754 algebraic identities (`0 ULP` equivalence, exact `-0.0`, `NaN`, and subnormal
//!   bit preservation): `x + -0.0 == x`, `x - +0.0 == x`, `x * 1.0 == x`, `x / 1.0 == x`,
//!   `-(-x) == x`, `abs(abs(x)) == abs(x)`, `abs(-x) == abs(x)`, `max(x, x) == x`,
//!   `min(x, x) == x`, commutativity of `Add`/`Multiply`/`Maximum`/`Minimum`, and identity
//!   `Transpose`/`Reshape`/`BroadcastInDim`/`Convert` folding.
//! - OpenXLA Shardy `sdy.reshard` coalescing (`reshard(reshard(x, S1), S2) == reshard(x, S2)`),
//!   identity reshard elimination (`reshard(x, sharding(x)) == x`), layout-preserving
//!   `Transpose`-elementwise commutation, and reshard-elementwise commutation/factoring.
//! - Bottom-up fixed-point cost extraction weighing Shardy ICI communication bytes + compute FLOPs.

use std::collections::{BTreeMap, BTreeSet};

use xlaxiom_core::CoreError;

use crate::error::IrError;
use crate::ir::{
    LiteralData, Module, OpKind, Operation, ReduceKind, SdyMesh, TensorSharding, TensorType,
    ValueId,
};
use crate::passes::CompilerPass;
use crate::verify::verify_module;

/// Equivalence class identifier within an [`EGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EClassId(pub usize);

/// Deterministic cost model and saturation budget for [`EGraphOptimizerPass`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EGraphCostConfig {
    /// Cost weight per byte of estimated Shardy ICI collective communication.
    pub ici_byte_weight: u64,
    /// Fixed per-op penalty on `sdy.reshard` to break ties in favor of fewer reshards.
    pub reshard_op_penalty: u64,
    /// Cost weight per floating-point/element arithmetic operation.
    pub flop_weight: u64,
    /// Fixed per-op weight for every emitted SSA op (guarantees acyclic extraction when `>= 1`).
    pub op_weight: u64,
    /// Maximum equality-saturation rewrite iterations.
    pub max_iterations: usize,
    /// Hard cap on total e-nodes inserted during saturation.
    pub max_nodes: usize,
    /// Hard cap on total e-classes created during saturation.
    pub max_classes: usize,
}

impl Default for EGraphCostConfig {
    fn default() -> Self {
        Self {
            ici_byte_weight: 1000,
            reshard_op_penalty: 500,
            flop_weight: 1,
            op_weight: 10,
            max_iterations: 12,
            max_nodes: 4096,
            max_classes: 2048,
        }
    }
}

/// Diagnostic saturation summary returned by [`EGraphOptimizerPass::run_with_stats`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EGraphStats {
    /// Number of equality-saturation iterations executed.
    pub iterations: usize,
    /// Number of live canonical e-classes after saturation.
    pub eclasses: usize,
    /// Number of canonical e-nodes across all live e-classes after saturation.
    pub enodes: usize,
    /// Total number of rewrite applications (new nodes or unions) performed.
    pub rewrites_applied: usize,
    /// `true` if saturation reached a fixed point before hitting iteration or node limits.
    pub saturated: bool,
}

/// Operation node stored inside an [`EGraph`] e-class with children referencing [`EClassId`]s.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ENodeOp {
    /// Module input parameter.
    Input {
        /// Original SSA input identifier.
        id: ValueId,
    },
    /// `stablehlo.constant`
    Constant {
        /// Bit-exact constant payload.
        value: LiteralData,
    },
    /// `stablehlo.abs`
    Abs(EClassId),
    /// `stablehlo.negate`
    Negate(EClassId),
    /// `stablehlo.sqrt`
    Sqrt(EClassId),
    /// `stablehlo.exponential`
    Exponential(EClassId),
    /// `stablehlo.log`
    Log(EClassId),
    /// `stablehlo.sine`
    Sine(EClassId),
    /// `stablehlo.cosine`
    Cosine(EClassId),
    /// `stablehlo.tanh`
    Tanh(EClassId),
    /// `stablehlo.convert`
    Convert(EClassId),
    /// `stablehlo.add`
    Add(EClassId, EClassId),
    /// `stablehlo.subtract`
    Subtract(EClassId, EClassId),
    /// `stablehlo.multiply`
    Multiply(EClassId, EClassId),
    /// `stablehlo.divide`
    Divide(EClassId, EClassId),
    /// `stablehlo.maximum`
    Maximum(EClassId, EClassId),
    /// `stablehlo.minimum`
    Minimum(EClassId, EClassId),
    /// `stablehlo.broadcast_in_dim`
    BroadcastInDim {
        /// Input e-class.
        input: EClassId,
        /// Target broadcast dimensions.
        broadcast_dimensions: Vec<usize>,
    },
    /// `stablehlo.reshape`
    Reshape(EClassId),
    /// `stablehlo.transpose`
    Transpose {
        /// Input e-class.
        input: EClassId,
        /// Axis permutation.
        permutation: Vec<usize>,
    },
    /// `stablehlo.dot_general`
    DotGeneral {
        /// Left operand e-class.
        lhs: EClassId,
        /// Right operand e-class.
        rhs: EClassId,
        /// Batching dims on `lhs`.
        lhs_batching_dims: Vec<usize>,
        /// Batching dims on `rhs`.
        rhs_batching_dims: Vec<usize>,
        /// Contracting dims on `lhs`.
        lhs_contracting_dims: Vec<usize>,
        /// Contracting dims on `rhs`.
        rhs_contracting_dims: Vec<usize>,
    },
    /// `stablehlo.reduce`
    Reduce {
        /// Input e-class.
        input: EClassId,
        /// Reduced dimensions.
        dimensions: Vec<usize>,
        /// Combiner kind.
        kind: ReduceKind,
    },
    /// `sdy.sharding_constraint`
    SdyShardingConstraint {
        /// Input e-class.
        input: EClassId,
        /// Constrained sharding.
        sharding: TensorSharding,
    },
    /// `sdy.reshard`
    SdyReshard {
        /// Input e-class.
        input: EClassId,
        /// Target sharding.
        sharding: TensorSharding,
    },
    /// `sdy.all_reduce`
    SdyAllReduce {
        /// Input e-class.
        input: EClassId,
        /// Reduced mesh axes.
        axes: Vec<String>,
        /// Combiner kind.
        kind: ReduceKind,
    },
    /// `sdy.all_gather`
    SdyAllGather {
        /// Input e-class.
        input: EClassId,
        /// Gathered tensor dimension.
        gather_dim: usize,
        /// Gathered mesh axes.
        axes: Vec<String>,
    },
    /// `sdy.reduce_scatter`
    SdyReduceScatter {
        /// Input e-class.
        input: EClassId,
        /// Scattered tensor dimension.
        scatter_dim: usize,
        /// Reduced/scattered mesh axes.
        axes: Vec<String>,
        /// Combiner kind.
        kind: ReduceKind,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnaryTag {
    Abs,
    Negate,
    Sqrt,
    Exponential,
    Log,
    Sine,
    Cosine,
    Tanh,
    Convert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinaryTag {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
}

impl ENodeOp {
    fn from_op_kind(op: &OpKind, map_id: &impl Fn(ValueId) -> EClassId) -> Self {
        match op {
            OpKind::Constant { value } => Self::Constant {
                value: value.clone(),
            },
            OpKind::Abs { input } => Self::Abs(map_id(*input)),
            OpKind::Negate { input } => Self::Negate(map_id(*input)),
            OpKind::Sqrt { input } => Self::Sqrt(map_id(*input)),
            OpKind::Exponential { input } => Self::Exponential(map_id(*input)),
            OpKind::Log { input } => Self::Log(map_id(*input)),
            OpKind::Sine { input } => Self::Sine(map_id(*input)),
            OpKind::Cosine { input } => Self::Cosine(map_id(*input)),
            OpKind::Tanh { input } => Self::Tanh(map_id(*input)),
            OpKind::Convert { input } => Self::Convert(map_id(*input)),
            OpKind::Add { lhs, rhs } => Self::Add(map_id(*lhs), map_id(*rhs)),
            OpKind::Subtract { lhs, rhs } => Self::Subtract(map_id(*lhs), map_id(*rhs)),
            OpKind::Multiply { lhs, rhs } => Self::Multiply(map_id(*lhs), map_id(*rhs)),
            OpKind::Divide { lhs, rhs } => Self::Divide(map_id(*lhs), map_id(*rhs)),
            OpKind::Maximum { lhs, rhs } => Self::Maximum(map_id(*lhs), map_id(*rhs)),
            OpKind::Minimum { lhs, rhs } => Self::Minimum(map_id(*lhs), map_id(*rhs)),
            OpKind::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => Self::BroadcastInDim {
                input: map_id(*input),
                broadcast_dimensions: broadcast_dimensions.clone(),
            },
            OpKind::Reshape { input } => Self::Reshape(map_id(*input)),
            OpKind::Transpose { input, permutation } => Self::Transpose {
                input: map_id(*input),
                permutation: permutation.clone(),
            },
            OpKind::DotGeneral {
                lhs,
                rhs,
                lhs_batching_dims,
                rhs_batching_dims,
                lhs_contracting_dims,
                rhs_contracting_dims,
            } => Self::DotGeneral {
                lhs: map_id(*lhs),
                rhs: map_id(*rhs),
                lhs_batching_dims: lhs_batching_dims.clone(),
                rhs_batching_dims: rhs_batching_dims.clone(),
                lhs_contracting_dims: lhs_contracting_dims.clone(),
                rhs_contracting_dims: rhs_contracting_dims.clone(),
            },
            OpKind::Reduce {
                input,
                dimensions,
                kind,
            } => Self::Reduce {
                input: map_id(*input),
                dimensions: dimensions.clone(),
                kind: *kind,
            },
            OpKind::SdyShardingConstraint { input, sharding } => Self::SdyShardingConstraint {
                input: map_id(*input),
                sharding: sharding.clone(),
            },
            OpKind::SdyReshard { input, sharding } => Self::SdyReshard {
                input: map_id(*input),
                sharding: sharding.clone(),
            },
            OpKind::SdyAllReduce { input, axes, kind } => Self::SdyAllReduce {
                input: map_id(*input),
                axes: axes.clone(),
                kind: *kind,
            },
            OpKind::SdyAllGather {
                input,
                gather_dim,
                axes,
            } => Self::SdyAllGather {
                input: map_id(*input),
                gather_dim: *gather_dim,
                axes: axes.clone(),
            },
            OpKind::SdyReduceScatter {
                input,
                scatter_dim,
                axes,
                kind,
            } => Self::SdyReduceScatter {
                input: map_id(*input),
                scatter_dim: *scatter_dim,
                axes: axes.clone(),
                kind: *kind,
            },
        }
    }

    fn to_op_kind(&self, map_class: &impl Fn(EClassId) -> ValueId) -> Option<OpKind> {
        Some(match self {
            Self::Input { .. } => return None,
            Self::Constant { value } => OpKind::Constant {
                value: value.clone(),
            },
            Self::Abs(x) => OpKind::Abs {
                input: map_class(*x),
            },
            Self::Negate(x) => OpKind::Negate {
                input: map_class(*x),
            },
            Self::Sqrt(x) => OpKind::Sqrt {
                input: map_class(*x),
            },
            Self::Exponential(x) => OpKind::Exponential {
                input: map_class(*x),
            },
            Self::Log(x) => OpKind::Log {
                input: map_class(*x),
            },
            Self::Sine(x) => OpKind::Sine {
                input: map_class(*x),
            },
            Self::Cosine(x) => OpKind::Cosine {
                input: map_class(*x),
            },
            Self::Tanh(x) => OpKind::Tanh {
                input: map_class(*x),
            },
            Self::Convert(x) => OpKind::Convert {
                input: map_class(*x),
            },
            Self::Add(l, r) => OpKind::Add {
                lhs: map_class(*l),
                rhs: map_class(*r),
            },
            Self::Subtract(l, r) => OpKind::Subtract {
                lhs: map_class(*l),
                rhs: map_class(*r),
            },
            Self::Multiply(l, r) => OpKind::Multiply {
                lhs: map_class(*l),
                rhs: map_class(*r),
            },
            Self::Divide(l, r) => OpKind::Divide {
                lhs: map_class(*l),
                rhs: map_class(*r),
            },
            Self::Maximum(l, r) => OpKind::Maximum {
                lhs: map_class(*l),
                rhs: map_class(*r),
            },
            Self::Minimum(l, r) => OpKind::Minimum {
                lhs: map_class(*l),
                rhs: map_class(*r),
            },
            Self::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => OpKind::BroadcastInDim {
                input: map_class(*input),
                broadcast_dimensions: broadcast_dimensions.clone(),
            },
            Self::Reshape(x) => OpKind::Reshape {
                input: map_class(*x),
            },
            Self::Transpose { input, permutation } => OpKind::Transpose {
                input: map_class(*input),
                permutation: permutation.clone(),
            },
            Self::DotGeneral {
                lhs,
                rhs,
                lhs_batching_dims,
                rhs_batching_dims,
                lhs_contracting_dims,
                rhs_contracting_dims,
            } => OpKind::DotGeneral {
                lhs: map_class(*lhs),
                rhs: map_class(*rhs),
                lhs_batching_dims: lhs_batching_dims.clone(),
                rhs_batching_dims: rhs_batching_dims.clone(),
                lhs_contracting_dims: lhs_contracting_dims.clone(),
                rhs_contracting_dims: rhs_contracting_dims.clone(),
            },
            Self::Reduce {
                input,
                dimensions,
                kind,
            } => OpKind::Reduce {
                input: map_class(*input),
                dimensions: dimensions.clone(),
                kind: *kind,
            },
            Self::SdyShardingConstraint { input, sharding } => OpKind::SdyShardingConstraint {
                input: map_class(*input),
                sharding: sharding.clone(),
            },
            Self::SdyReshard { input, sharding } => OpKind::SdyReshard {
                input: map_class(*input),
                sharding: sharding.clone(),
            },
            Self::SdyAllReduce { input, axes, kind } => OpKind::SdyAllReduce {
                input: map_class(*input),
                axes: axes.clone(),
                kind: *kind,
            },
            Self::SdyAllGather {
                input,
                gather_dim,
                axes,
            } => OpKind::SdyAllGather {
                input: map_class(*input),
                gather_dim: *gather_dim,
                axes: axes.clone(),
            },
            Self::SdyReduceScatter {
                input,
                scatter_dim,
                axes,
                kind,
            } => OpKind::SdyReduceScatter {
                input: map_class(*input),
                scatter_dim: *scatter_dim,
                axes: axes.clone(),
                kind: *kind,
            },
        })
    }

    fn canonicalize(&self, mut find: impl FnMut(EClassId) -> EClassId) -> Self {
        match self {
            Self::Input { id } => Self::Input { id: *id },
            Self::Constant { value } => Self::Constant {
                value: value.clone(),
            },
            Self::Abs(x) => Self::Abs(find(*x)),
            Self::Negate(x) => Self::Negate(find(*x)),
            Self::Sqrt(x) => Self::Sqrt(find(*x)),
            Self::Exponential(x) => Self::Exponential(find(*x)),
            Self::Log(x) => Self::Log(find(*x)),
            Self::Sine(x) => Self::Sine(find(*x)),
            Self::Cosine(x) => Self::Cosine(find(*x)),
            Self::Tanh(x) => Self::Tanh(find(*x)),
            Self::Convert(x) => Self::Convert(find(*x)),
            Self::Add(l, r) => Self::Add(find(*l), find(*r)),
            Self::Subtract(l, r) => Self::Subtract(find(*l), find(*r)),
            Self::Multiply(l, r) => Self::Multiply(find(*l), find(*r)),
            Self::Divide(l, r) => Self::Divide(find(*l), find(*r)),
            Self::Maximum(l, r) => Self::Maximum(find(*l), find(*r)),
            Self::Minimum(l, r) => Self::Minimum(find(*l), find(*r)),
            Self::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => Self::BroadcastInDim {
                input: find(*input),
                broadcast_dimensions: broadcast_dimensions.clone(),
            },
            Self::Reshape(x) => Self::Reshape(find(*x)),
            Self::Transpose { input, permutation } => Self::Transpose {
                input: find(*input),
                permutation: permutation.clone(),
            },
            Self::DotGeneral {
                lhs,
                rhs,
                lhs_batching_dims,
                rhs_batching_dims,
                lhs_contracting_dims,
                rhs_contracting_dims,
            } => Self::DotGeneral {
                lhs: find(*lhs),
                rhs: find(*rhs),
                lhs_batching_dims: lhs_batching_dims.clone(),
                rhs_batching_dims: rhs_batching_dims.clone(),
                lhs_contracting_dims: lhs_contracting_dims.clone(),
                rhs_contracting_dims: rhs_contracting_dims.clone(),
            },
            Self::Reduce {
                input,
                dimensions,
                kind,
            } => Self::Reduce {
                input: find(*input),
                dimensions: dimensions.clone(),
                kind: *kind,
            },
            Self::SdyShardingConstraint { input, sharding } => Self::SdyShardingConstraint {
                input: find(*input),
                sharding: sharding.clone(),
            },
            Self::SdyReshard { input, sharding } => Self::SdyReshard {
                input: find(*input),
                sharding: sharding.clone(),
            },
            Self::SdyAllReduce { input, axes, kind } => Self::SdyAllReduce {
                input: find(*input),
                axes: axes.clone(),
                kind: *kind,
            },
            Self::SdyAllGather {
                input,
                gather_dim,
                axes,
            } => Self::SdyAllGather {
                input: find(*input),
                gather_dim: *gather_dim,
                axes: axes.clone(),
            },
            Self::SdyReduceScatter {
                input,
                scatter_dim,
                axes,
                kind,
            } => Self::SdyReduceScatter {
                input: find(*input),
                scatter_dim: *scatter_dim,
                axes: axes.clone(),
                kind: *kind,
            },
        }
    }

    fn children(&self) -> Vec<EClassId> {
        match self {
            Self::Input { .. } | Self::Constant { .. } => Vec::new(),
            Self::Abs(x)
            | Self::Negate(x)
            | Self::Sqrt(x)
            | Self::Exponential(x)
            | Self::Log(x)
            | Self::Sine(x)
            | Self::Cosine(x)
            | Self::Tanh(x)
            | Self::Convert(x)
            | Self::Reshape(x)
            | Self::BroadcastInDim { input: x, .. }
            | Self::Transpose { input: x, .. }
            | Self::Reduce { input: x, .. }
            | Self::SdyShardingConstraint { input: x, .. }
            | Self::SdyReshard { input: x, .. }
            | Self::SdyAllReduce { input: x, .. }
            | Self::SdyAllGather { input: x, .. }
            | Self::SdyReduceScatter { input: x, .. } => vec![*x],
            Self::Add(l, r)
            | Self::Subtract(l, r)
            | Self::Multiply(l, r)
            | Self::Divide(l, r)
            | Self::Maximum(l, r)
            | Self::Minimum(l, r)
            | Self::DotGeneral { lhs: l, rhs: r, .. } => vec![*l, *r],
        }
    }

    fn unary_parts(&self) -> Option<(UnaryTag, EClassId)> {
        Some(match *self {
            Self::Abs(x) => (UnaryTag::Abs, x),
            Self::Negate(x) => (UnaryTag::Negate, x),
            Self::Sqrt(x) => (UnaryTag::Sqrt, x),
            Self::Exponential(x) => (UnaryTag::Exponential, x),
            Self::Log(x) => (UnaryTag::Log, x),
            Self::Sine(x) => (UnaryTag::Sine, x),
            Self::Cosine(x) => (UnaryTag::Cosine, x),
            Self::Tanh(x) => (UnaryTag::Tanh, x),
            Self::Convert(x) => (UnaryTag::Convert, x),
            _ => return None,
        })
    }

    fn from_unary(tag: UnaryTag, x: EClassId) -> Self {
        match tag {
            UnaryTag::Abs => Self::Abs(x),
            UnaryTag::Negate => Self::Negate(x),
            UnaryTag::Sqrt => Self::Sqrt(x),
            UnaryTag::Exponential => Self::Exponential(x),
            UnaryTag::Log => Self::Log(x),
            UnaryTag::Sine => Self::Sine(x),
            UnaryTag::Cosine => Self::Cosine(x),
            UnaryTag::Tanh => Self::Tanh(x),
            UnaryTag::Convert => Self::Convert(x),
        }
    }

    fn binary_parts(&self) -> Option<(BinaryTag, EClassId, EClassId)> {
        Some(match *self {
            Self::Add(l, r) => (BinaryTag::Add, l, r),
            Self::Subtract(l, r) => (BinaryTag::Subtract, l, r),
            Self::Multiply(l, r) => (BinaryTag::Multiply, l, r),
            Self::Divide(l, r) => (BinaryTag::Divide, l, r),
            Self::Maximum(l, r) => (BinaryTag::Maximum, l, r),
            Self::Minimum(l, r) => (BinaryTag::Minimum, l, r),
            _ => return None,
        })
    }

    fn from_binary(tag: BinaryTag, l: EClassId, r: EClassId) -> Self {
        match tag {
            BinaryTag::Add => Self::Add(l, r),
            BinaryTag::Subtract => Self::Subtract(l, r),
            BinaryTag::Multiply => Self::Multiply(l, r),
            BinaryTag::Divide => Self::Divide(l, r),
            BinaryTag::Maximum => Self::Maximum(l, r),
            BinaryTag::Minimum => Self::Minimum(l, r),
        }
    }
}

#[derive(Debug, Clone)]
struct EClassData {
    ty: TensorType,
    sharding: Option<TensorSharding>,
    nodes: BTreeSet<ENodeOp>,
}

type HashConsKey = (ENodeOp, TensorType, Option<TensorSharding>);

/// Deterministic typed E-Graph supporting congruence closure and union-find over StableHLO/Shardy IR.
#[derive(Debug, Clone)]
pub struct EGraph {
    parent: Vec<usize>,
    classes: BTreeMap<EClassId, EClassData>,
    hashcons: BTreeMap<HashConsKey, EClassId>,
    dirty: bool,
    total_nodes_added: usize,
}

impl Default for EGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl EGraph {
    /// Creates an empty deterministic [`EGraph`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            parent: Vec::new(),
            classes: BTreeMap::new(),
            hashcons: BTreeMap::new(),
            dirty: false,
            total_nodes_added: 0,
        }
    }

    /// Finds the canonical representative [`EClassId`] for `id` with path compression.
    pub fn find(&mut self, id: EClassId) -> EClassId {
        let mut cur = id.0;
        while self.parent[cur] != cur {
            cur = self.parent[cur];
        }
        let root = cur;
        let mut node = id.0;
        while self.parent[node] != root {
            let next = self.parent[node];
            self.parent[node] = root;
            node = next;
        }
        EClassId(root)
    }

    /// Finds the canonical representative without mutating path compression state.
    #[must_use]
    pub fn find_readonly(&self, id: EClassId) -> EClassId {
        let mut cur = id.0;
        while self.parent[cur] != cur {
            cur = self.parent[cur];
        }
        EClassId(cur)
    }

    /// Number of live canonical e-classes.
    #[must_use]
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// Number of canonical e-nodes currently stored across all live e-classes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.classes.values().map(|c| c.nodes.len()).sum()
    }

    /// Inserts an e-node with its exact [`TensorType`] and [`TensorSharding`], returning its e-class.
    pub fn add(
        &mut self,
        node: ENodeOp,
        ty: TensorType,
        sharding: Option<TensorSharding>,
    ) -> EClassId {
        let canon = node.canonicalize(|id| self.find(id));
        let key = (canon.clone(), ty.clone(), sharding.clone());
        if let Some(&existing) = self.hashcons.get(&key) {
            return self.find(existing);
        }

        let id = EClassId(self.parent.len());
        self.parent.push(id.0);
        let mut nodes = BTreeSet::new();
        nodes.insert(canon);
        self.classes.insert(
            id,
            EClassData {
                ty,
                sharding,
                nodes,
            },
        );
        self.hashcons.insert(key, id);
        self.total_nodes_added += 1;
        id
    }

    /// Merges two e-classes when they share identical [`TensorType`] and [`TensorSharding`].
    ///
    /// Uses deterministic lowest-`EClassId` representative selection. Returns `true` if a new
    /// equivalence was established.
    pub fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        // Deterministic canonical representative: lowest EClassId wins.
        let (keep, drop_id) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        let compatible = match (self.classes.get(&keep), self.classes.get(&drop_id)) {
            (Some(k), Some(d)) => k.ty == d.ty && k.sharding == d.sharding,
            _ => false,
        };
        if !compatible {
            return false;
        }
        self.parent[drop_id.0] = keep.0;
        if let Some(dropped) = self.classes.remove(&drop_id) {
            if let Some(kept) = self.classes.get_mut(&keep) {
                kept.nodes.extend(dropped.nodes);
            }
        }
        self.dirty = true;
        true
    }

    /// Restores full congruence closure across all e-classes and hashcons entries deterministically.
    pub fn rebuild(&mut self) {
        if !self.dirty {
            return;
        }
        loop {
            self.dirty = false;
            let class_ids: Vec<EClassId> = self.classes.keys().copied().collect();
            let mut new_hashcons: BTreeMap<HashConsKey, EClassId> = BTreeMap::new();
            let mut pending_unions: Vec<(EClassId, EClassId)> = Vec::new();

            for cid in class_ids {
                let rep = self.find(cid);
                let Some(data) = self.classes.get(&rep) else {
                    continue;
                };
                let ty = data.ty.clone();
                let sharding = data.sharding.clone();
                let old_nodes: Vec<ENodeOp> = data.nodes.iter().cloned().collect();
                let mut canon_nodes = BTreeSet::new();

                for n in old_nodes {
                    let cn = n.canonicalize(|child| self.find(child));
                    let key = (cn.clone(), ty.clone(), sharding.clone());
                    if let Some(&prev_class) = new_hashcons.get(&key) {
                        let prev_rep = self.find(prev_class);
                        if prev_rep != rep {
                            pending_unions.push((prev_rep, rep));
                        }
                    } else {
                        new_hashcons.insert(key, rep);
                    }
                    canon_nodes.insert(cn);
                }

                if let Some(entry) = self.classes.get_mut(&rep) {
                    entry.nodes = canon_nodes;
                }
            }

            self.hashcons = new_hashcons;
            let mut merged_any = false;
            for (u, v) in pending_unions {
                if self.union(u, v) {
                    merged_any = true;
                }
            }
            if !merged_any {
                break;
            }
        }
        self.dirty = false;
    }

    fn class_meta(&self, id: EClassId) -> Option<(&TensorType, Option<&TensorSharding>)> {
        let rep = self.find_readonly(id);
        self.classes.get(&rep).map(|c| (&c.ty, c.sharding.as_ref()))
    }

    fn class_constants(&self, id: EClassId) -> Vec<&LiteralData> {
        let rep = self.find_readonly(id);
        let Some(c) = self.classes.get(&rep) else {
            return Vec::new();
        };
        c.nodes
            .iter()
            .filter_map(|n| match n {
                ENodeOp::Constant { value } => Some(value),
                _ => None,
            })
            .collect()
    }
}

/// Deterministic E-Graph equality saturation and Shardy ICI / FLOP cost-minimizing compiler pass.
#[derive(Debug, Clone, Default)]
pub struct EGraphOptimizerPass {
    config: EGraphCostConfig,
}

impl EGraphOptimizerPass {
    /// Creates an [`EGraphOptimizerPass`] with default IEEE-754-sound and Shardy ICI cost settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`EGraphOptimizerPass`] with a custom [`EGraphCostConfig`].
    #[must_use]
    pub fn with_config(config: EGraphCostConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`EGraphCostConfig`].
    #[must_use]
    pub fn config(&self) -> &EGraphCostConfig {
        &self.config
    }

    /// Runs equality saturation and cost-guided extraction, returning the optimized [`Module`]
    /// together with deterministic [`EGraphStats`].
    pub fn run_with_stats(&self, module: &Module) -> Result<(Module, EGraphStats), IrError> {
        verify_module(module)?;

        let meshes: BTreeMap<&str, &SdyMesh> =
            module.meshes.iter().map(|m| (m.name.as_str(), m)).collect();

        let mut egraph = EGraph::new();
        let mut val_to_class: BTreeMap<ValueId, EClassId> = BTreeMap::new();

        for arg in &module.inputs {
            let cid = egraph.add(
                ENodeOp::Input { id: arg.id },
                arg.ty.clone(),
                arg.sharding.clone(),
            );
            val_to_class.insert(arg.id, cid);
        }

        for op in &module.ops {
            let enode = ENodeOp::from_op_kind(&op.op, &|id| val_to_class[&id]);
            let cid = egraph.add(enode, op.ty.clone(), op.sharding.clone());
            val_to_class.insert(op.result, cid);
        }

        let output_classes: Vec<EClassId> =
            module.outputs.iter().map(|id| val_to_class[id]).collect();

        let stats = saturate_egraph(&mut egraph, &self.config);
        let optimized =
            extract_module(module, &mut egraph, &output_classes, &meshes, &self.config)?;
        verify_module(&optimized)?;

        Ok((optimized, stats))
    }
}

impl CompilerPass for EGraphOptimizerPass {
    fn name(&self) -> &'static str {
        "egraph-equality-saturation"
    }

    fn run(&self, module: &Module) -> Result<Module, IrError> {
        self.run_with_stats(module).map(|(m, _)| m)
    }
}

fn is_clean_sharding(s: &TensorSharding) -> bool {
    s.unreduced_axes.is_empty()
}

fn transpose_sharding(sharding: &TensorSharding, permutation: &[usize]) -> TensorSharding {
    let dim_shardings = permutation
        .iter()
        .map(|&ax| sharding.dim_shardings[ax].clone())
        .collect();
    TensorSharding {
        mesh_name: sharding.mesh_name.clone(),
        dim_shardings,
        replicated_axes: sharding.replicated_axes.clone(),
        unreduced_axes: sharding.unreduced_axes.clone(),
    }
}

fn inverse_transpose_sharding(sharding: &TensorSharding, permutation: &[usize]) -> TensorSharding {
    let mut dim_shardings = vec![crate::ir::DimSharding::replicated(); permutation.len()];
    for (out_d, &in_d) in permutation.iter().enumerate() {
        dim_shardings[in_d] = sharding.dim_shardings[out_d].clone();
    }
    TensorSharding {
        mesh_name: sharding.mesh_name.clone(),
        dim_shardings,
        replicated_axes: sharding.replicated_axes.clone(),
        unreduced_axes: sharding.unreduced_axes.clone(),
    }
}

fn sharding_matches_transpose(
    in_sharding: Option<&TensorSharding>,
    out_sharding: Option<&TensorSharding>,
    permutation: &[usize],
) -> bool {
    match (in_sharding, out_sharding) {
        (None, None) => true,
        (Some(ins), Some(outs)) => &transpose_sharding(ins, permutation) == outs,
        _ => false,
    }
}

#[derive(Debug, Clone)]
struct IntermediateRewrite {
    target: EClassId,
    inter_node: ENodeOp,
    inter_ty: TensorType,
    inter_sharding: Option<TensorSharding>,
    outer_builder: OuterNodeBuilder,
    outer_ty: TensorType,
    outer_sharding: Option<TensorSharding>,
}

#[derive(Debug, Clone)]
struct AddAndUnionRewrite {
    target: EClassId,
    node: ENodeOp,
    ty: TensorType,
    sharding: Option<TensorSharding>,
}

#[derive(Debug, Clone)]
enum RewriteAction {
    Union(EClassId, EClassId),
    AddAndUnion(Box<AddAndUnionRewrite>),
    AddIntermediateThenUnion(Box<IntermediateRewrite>),
}

#[derive(Debug, Clone)]
enum OuterNodeBuilder {
    Unary(UnaryTag),
    Transpose(Vec<usize>),
    SdyReshard(TensorSharding),
}

impl OuterNodeBuilder {
    fn build(&self, inner: EClassId) -> ENodeOp {
        match self {
            Self::Unary(tag) => ENodeOp::from_unary(*tag, inner),
            Self::Transpose(perm) => ENodeOp::Transpose {
                input: inner,
                permutation: perm.clone(),
            },
            Self::SdyReshard(sharding) => ENodeOp::SdyReshard {
                input: inner,
                sharding: sharding.clone(),
            },
        }
    }
}

fn saturate_egraph(egraph: &mut EGraph, config: &EGraphCostConfig) -> EGraphStats {
    let mut iterations = 0usize;
    let mut rewrites_applied = 0usize;
    let mut saturated = false;

    for _ in 0..config.max_iterations {
        if egraph.node_count() >= config.max_nodes || egraph.class_count() >= config.max_classes {
            break;
        }
        iterations += 1;

        let actions = collect_rewrite_actions(egraph);
        let mut iter_changes = 0usize;

        for action in actions {
            if egraph.node_count() >= config.max_nodes || egraph.class_count() >= config.max_classes
            {
                break;
            }
            match action {
                RewriteAction::Union(a, b) => {
                    if egraph.union(a, b) {
                        iter_changes += 1;
                    }
                }
                RewriteAction::AddAndUnion(rew) => {
                    let AddAndUnionRewrite {
                        target,
                        node,
                        ty,
                        sharding,
                    } = *rew;
                    let prev_nodes = egraph.total_nodes_added;
                    let added = egraph.add(node, ty, sharding);
                    let merged = egraph.union(target, added);
                    if merged || egraph.total_nodes_added > prev_nodes {
                        iter_changes += 1;
                    }
                }
                RewriteAction::AddIntermediateThenUnion(rew) => {
                    let IntermediateRewrite {
                        target,
                        inter_node,
                        inter_ty,
                        inter_sharding,
                        outer_builder,
                        outer_ty,
                        outer_sharding,
                    } = *rew;
                    let prev_nodes = egraph.total_nodes_added;
                    let inter_id = egraph.add(inter_node, inter_ty, inter_sharding);
                    let outer_node = outer_builder.build(inter_id);
                    let outer_id = egraph.add(outer_node, outer_ty, outer_sharding);
                    let merged = egraph.union(target, outer_id);
                    if merged || egraph.total_nodes_added > prev_nodes {
                        iter_changes += 1;
                    }
                }
            }
        }

        egraph.rebuild();
        rewrites_applied += iter_changes;
        if iter_changes == 0 {
            saturated = true;
            break;
        }
    }

    EGraphStats {
        iterations,
        eclasses: egraph.class_count(),
        enodes: egraph.node_count(),
        rewrites_applied,
        saturated,
    }
}

fn collect_rewrite_actions(egraph: &EGraph) -> Vec<RewriteAction> {
    let mut actions = Vec::new();

    for (&cid, cdata) in &egraph.classes {
        let out_ty = &cdata.ty;
        let out_sh = cdata.sharding.as_ref();

        for node in &cdata.nodes {
            // 1. IEEE-754-sound algebraic identities (0-ULP, exact -0.0 / NaN / subnormals).
            match node {
                ENodeOp::Add(lhs, rhs) => {
                    let l_is_id = egraph
                        .class_constants(*lhs)
                        .iter()
                        .any(|lit| lit.is_splat_neg_zero() || lit.is_splat_int_zero());
                    let r_is_id = egraph
                        .class_constants(*rhs)
                        .iter()
                        .any(|lit| lit.is_splat_neg_zero() || lit.is_splat_int_zero());
                    if r_is_id {
                        actions.push(RewriteAction::Union(cid, *lhs));
                    }
                    if l_is_id {
                        actions.push(RewriteAction::Union(cid, *rhs));
                    }
                    if lhs != rhs {
                        let swapped = ENodeOp::Add(*rhs, *lhs);
                        if !cdata.nodes.contains(&swapped) {
                            actions.push(RewriteAction::AddAndUnion(Box::new(
                                AddAndUnionRewrite {
                                    target: cid,
                                    node: swapped,
                                    ty: out_ty.clone(),
                                    sharding: out_sh.cloned(),
                                },
                            )));
                        }
                    }
                }
                ENodeOp::Subtract(lhs, rhs) => {
                    let r_is_id = egraph
                        .class_constants(*rhs)
                        .iter()
                        .any(|lit| lit.is_splat_pos_zero() || lit.is_splat_int_zero());
                    if r_is_id {
                        actions.push(RewriteAction::Union(cid, *lhs));
                    }
                }
                ENodeOp::Multiply(lhs, rhs) => {
                    let l_is_one = egraph
                        .class_constants(*lhs)
                        .iter()
                        .any(|lit| lit.is_splat_one());
                    let r_is_one = egraph
                        .class_constants(*rhs)
                        .iter()
                        .any(|lit| lit.is_splat_one());
                    if r_is_one {
                        actions.push(RewriteAction::Union(cid, *lhs));
                    }
                    if l_is_one {
                        actions.push(RewriteAction::Union(cid, *rhs));
                    }
                    if lhs != rhs {
                        let swapped = ENodeOp::Multiply(*rhs, *lhs);
                        if !cdata.nodes.contains(&swapped) {
                            actions.push(RewriteAction::AddAndUnion(Box::new(
                                AddAndUnionRewrite {
                                    target: cid,
                                    node: swapped,
                                    ty: out_ty.clone(),
                                    sharding: out_sh.cloned(),
                                },
                            )));
                        }
                    }
                }
                ENodeOp::Divide(lhs, rhs) => {
                    let r_is_one = egraph
                        .class_constants(*rhs)
                        .iter()
                        .any(|lit| lit.is_splat_one());
                    if r_is_one {
                        actions.push(RewriteAction::Union(cid, *lhs));
                    }
                }
                ENodeOp::Maximum(lhs, rhs) => {
                    if lhs == rhs {
                        actions.push(RewriteAction::Union(cid, *lhs));
                    } else {
                        let swapped = ENodeOp::Maximum(*rhs, *lhs);
                        if !cdata.nodes.contains(&swapped) {
                            actions.push(RewriteAction::AddAndUnion(Box::new(
                                AddAndUnionRewrite {
                                    target: cid,
                                    node: swapped,
                                    ty: out_ty.clone(),
                                    sharding: out_sh.cloned(),
                                },
                            )));
                        }
                    }
                }
                ENodeOp::Minimum(lhs, rhs) => {
                    if lhs == rhs {
                        actions.push(RewriteAction::Union(cid, *lhs));
                    } else {
                        let swapped = ENodeOp::Minimum(*rhs, *lhs);
                        if !cdata.nodes.contains(&swapped) {
                            actions.push(RewriteAction::AddAndUnion(Box::new(
                                AddAndUnionRewrite {
                                    target: cid,
                                    node: swapped,
                                    ty: out_ty.clone(),
                                    sharding: out_sh.cloned(),
                                },
                            )));
                        }
                    }
                }
                ENodeOp::Negate(inner) => {
                    let inner_rep = egraph.find_readonly(*inner);
                    if let Some(inner_data) = egraph.classes.get(&inner_rep) {
                        for inner_node in &inner_data.nodes {
                            if let ENodeOp::Negate(x) = inner_node {
                                actions.push(RewriteAction::Union(cid, *x));
                            }
                        }
                    }
                }
                ENodeOp::Abs(inner) => {
                    let inner_rep = egraph.find_readonly(*inner);
                    if let Some(inner_data) = egraph.classes.get(&inner_rep) {
                        for inner_node in &inner_data.nodes {
                            match inner_node {
                                ENodeOp::Abs(_) => {
                                    actions.push(RewriteAction::Union(cid, inner_rep));
                                }
                                ENodeOp::Negate(x) => {
                                    let abs_x = ENodeOp::Abs(*x);
                                    if !cdata.nodes.contains(&abs_x) {
                                        actions.push(RewriteAction::AddAndUnion(Box::new(
                                            AddAndUnionRewrite {
                                                target: cid,
                                                node: abs_x,
                                                ty: out_ty.clone(),
                                                sharding: out_sh.cloned(),
                                            },
                                        )));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                ENodeOp::Reshape(input)
                | ENodeOp::BroadcastInDim { input, .. }
                | ENodeOp::Convert(input) => {
                    if let Some((in_ty, in_sh)) = egraph.class_meta(*input) {
                        if in_ty == out_ty && in_sh == out_sh {
                            actions.push(RewriteAction::Union(cid, *input));
                        }
                    }
                }
                ENodeOp::Transpose { input, permutation } => {
                    let is_identity = permutation.iter().enumerate().all(|(i, &p)| i == p);
                    if is_identity {
                        actions.push(RewriteAction::Union(cid, *input));
                    }
                    let in_rep = egraph.find_readonly(*input);
                    if let Some(in_data) = egraph.classes.get(&in_rep) {
                        for in_node in &in_data.nodes {
                            // Transpose composition: Transpose(Transpose(x, p1), p2) == Transpose(x, p1[p2[i]])
                            if let ENodeOp::Transpose {
                                input: x,
                                permutation: p1,
                            } = in_node
                            {
                                let composed: Vec<usize> =
                                    permutation.iter().map(|&idx| p1[idx]).collect();
                                if composed.iter().enumerate().all(|(i, &p)| i == p) {
                                    actions.push(RewriteAction::Union(cid, *x));
                                } else {
                                    let cand = ENodeOp::Transpose {
                                        input: *x,
                                        permutation: composed,
                                    };
                                    if !cdata.nodes.contains(&cand) {
                                        actions.push(RewriteAction::AddAndUnion(Box::new(
                                            AddAndUnionRewrite {
                                                target: cid,
                                                node: cand,
                                                ty: out_ty.clone(),
                                                sharding: out_sh.cloned(),
                                            },
                                        )));
                                    }
                                }
                            }
                            // Layout-preserving Transpose-Elementwise commutation:
                            // Transpose(f(x), perm) == f(Transpose(x, perm))
                            if let Some((utag, x)) = in_node.unary_parts() {
                                if let Some((x_ty, x_sh)) = egraph.class_meta(x) {
                                    if sharding_matches_transpose(x_sh, out_sh, permutation) {
                                        let tx_ty =
                                            TensorType::new(out_ty.shape.clone(), x_ty.dtype);
                                        let tx_node = ENodeOp::Transpose {
                                            input: x,
                                            permutation: permutation.clone(),
                                        };
                                        actions.push(RewriteAction::AddIntermediateThenUnion(
                                            Box::new(IntermediateRewrite {
                                                target: cid,
                                                inter_node: tx_node,
                                                inter_ty: tx_ty,
                                                inter_sharding: out_sh.cloned(),
                                                outer_builder: OuterNodeBuilder::Unary(utag),
                                                outer_ty: out_ty.clone(),
                                                outer_sharding: out_sh.cloned(),
                                            }),
                                        ));
                                    }
                                }
                            }
                            // Transpose(SdyReshard(x, s_mid), perm) == SdyReshard(Transpose(x, perm), out_sh)
                            if let ENodeOp::SdyReshard {
                                input: x,
                                sharding: s_mid,
                            } = in_node
                            {
                                if let (Some((x_ty, Some(x_sh))), Some(o_sh)) =
                                    (egraph.class_meta(*x), out_sh)
                                {
                                    if is_clean_sharding(x_sh)
                                        && is_clean_sharding(s_mid)
                                        && is_clean_sharding(o_sh)
                                        && x_sh.mesh_name == o_sh.mesh_name
                                        && &transpose_sharding(s_mid, permutation) == o_sh
                                    {
                                        let tx_sh = transpose_sharding(x_sh, permutation);
                                        let tx_ty =
                                            TensorType::new(out_ty.shape.clone(), x_ty.dtype);
                                        actions.push(RewriteAction::AddIntermediateThenUnion(
                                            Box::new(IntermediateRewrite {
                                                target: cid,
                                                inter_node: ENodeOp::Transpose {
                                                    input: *x,
                                                    permutation: permutation.clone(),
                                                },
                                                inter_ty: tx_ty,
                                                inter_sharding: Some(tx_sh),
                                                outer_builder: OuterNodeBuilder::SdyReshard(
                                                    o_sh.clone(),
                                                ),
                                                outer_ty: out_ty.clone(),
                                                outer_sharding: Some(o_sh.clone()),
                                            }),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                // 2. Shardy sdy.reshard coalescing, identity elimination, and commutation.
                ENodeOp::SdyReshard { input, sharding } if is_clean_sharding(sharding) => {
                    if let Some((_, in_sh)) = egraph.class_meta(*input) {
                        if in_sh == Some(sharding) {
                            actions.push(RewriteAction::Union(cid, *input));
                        }
                    }
                    let in_rep = egraph.find_readonly(*input);
                    if let Some(in_data) = egraph.classes.get(&in_rep) {
                        for in_node in &in_data.nodes {
                            match in_node {
                                // Multi-hop reshard coalescing:
                                // reshard(reshard(x, s1), s2) == reshard(x, s2)
                                ENodeOp::SdyReshard {
                                    input: x,
                                    sharding: s1,
                                }
                                | ENodeOp::SdyShardingConstraint {
                                    input: x,
                                    sharding: s1,
                                } => {
                                    if is_clean_sharding(s1) && s1.mesh_name == sharding.mesh_name {
                                        let x_clean = egraph
                                            .class_meta(*x)
                                            .and_then(|(_, s)| s)
                                            .map_or(true, is_clean_sharding);
                                        if x_clean {
                                            let cand = ENodeOp::SdyReshard {
                                                input: *x,
                                                sharding: sharding.clone(),
                                            };
                                            if !cdata.nodes.contains(&cand) {
                                                actions.push(RewriteAction::AddAndUnion(Box::new(
                                                    AddAndUnionRewrite {
                                                        target: cid,
                                                        node: cand,
                                                        ty: out_ty.clone(),
                                                        sharding: out_sh.cloned(),
                                                    },
                                                )));
                                            }
                                        }
                                    }
                                }
                                // SdyReshard(Transpose(x, perm), s_out) ==
                                //   Transpose(SdyReshard(x, inv_perm(s_out)), perm)
                                ENodeOp::Transpose {
                                    input: x,
                                    permutation,
                                } => {
                                    if let Some((x_ty, Some(x_sh))) = egraph.class_meta(*x) {
                                        if is_clean_sharding(x_sh)
                                            && x_sh.mesh_name == sharding.mesh_name
                                        {
                                            let s_in_target =
                                                inverse_transpose_sharding(sharding, permutation);
                                            actions.push(RewriteAction::AddIntermediateThenUnion(
                                                Box::new(IntermediateRewrite {
                                                    target: cid,
                                                    inter_node: ENodeOp::SdyReshard {
                                                        input: *x,
                                                        sharding: s_in_target.clone(),
                                                    },
                                                    inter_ty: x_ty.clone(),
                                                    inter_sharding: Some(s_in_target),
                                                    outer_builder: OuterNodeBuilder::Transpose(
                                                        permutation.clone(),
                                                    ),
                                                    outer_ty: out_ty.clone(),
                                                    outer_sharding: out_sh.cloned(),
                                                }),
                                            ));
                                        }
                                    }
                                }
                                _ => {
                                    // SdyReshard(f(x), s_out) == f(SdyReshard(x, s_out))
                                    if let Some((utag, x)) = in_node.unary_parts() {
                                        if let Some((x_ty, Some(x_sh))) = egraph.class_meta(x) {
                                            if is_clean_sharding(x_sh)
                                                && x_sh.mesh_name == sharding.mesh_name
                                            {
                                                actions.push(
                                                    RewriteAction::AddIntermediateThenUnion(
                                                        Box::new(IntermediateRewrite {
                                                            target: cid,
                                                            inter_node: ENodeOp::SdyReshard {
                                                                input: x,
                                                                sharding: sharding.clone(),
                                                            },
                                                            inter_ty: x_ty.clone(),
                                                            inter_sharding: Some(sharding.clone()),
                                                            outer_builder: OuterNodeBuilder::Unary(
                                                                utag,
                                                            ),
                                                            outer_ty: out_ty.clone(),
                                                            outer_sharding: out_sh.cloned(),
                                                        }),
                                                    ),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }

            // 3. Unary elementwise commutation over Transpose and SdyReshard:
            //    f(Transpose(x, perm)) == Transpose(f(x), perm)
            //    f(SdyReshard(x, s_out)) == SdyReshard(f(x), s_out)
            if let Some((utag, inner)) = node.unary_parts() {
                let inner_rep = egraph.find_readonly(inner);
                if let Some(inner_data) = egraph.classes.get(&inner_rep) {
                    for inner_node in &inner_data.nodes {
                        match inner_node {
                            ENodeOp::Transpose {
                                input: x,
                                permutation,
                            } => {
                                if let Some((x_ty, x_sh)) = egraph.class_meta(*x) {
                                    if sharding_matches_transpose(x_sh, out_sh, permutation) {
                                        let fx_ty =
                                            TensorType::new(x_ty.shape.clone(), out_ty.dtype);
                                        actions.push(RewriteAction::AddIntermediateThenUnion(
                                            Box::new(IntermediateRewrite {
                                                target: cid,
                                                inter_node: ENodeOp::from_unary(utag, *x),
                                                inter_ty: fx_ty,
                                                inter_sharding: x_sh.cloned(),
                                                outer_builder: OuterNodeBuilder::Transpose(
                                                    permutation.clone(),
                                                ),
                                                outer_ty: out_ty.clone(),
                                                outer_sharding: out_sh.cloned(),
                                            }),
                                        ));
                                    }
                                }
                            }
                            ENodeOp::SdyReshard {
                                input: x,
                                sharding: s_out,
                            } => {
                                if let (Some((x_ty, Some(x_sh))), Some(o_sh)) =
                                    (egraph.class_meta(*x), out_sh)
                                {
                                    if o_sh == s_out
                                        && is_clean_sharding(x_sh)
                                        && is_clean_sharding(s_out)
                                        && x_sh.mesh_name == s_out.mesh_name
                                    {
                                        let fx_ty =
                                            TensorType::new(x_ty.shape.clone(), out_ty.dtype);
                                        actions.push(RewriteAction::AddIntermediateThenUnion(
                                            Box::new(IntermediateRewrite {
                                                target: cid,
                                                inter_node: ENodeOp::from_unary(utag, *x),
                                                inter_ty: fx_ty,
                                                inter_sharding: Some(x_sh.clone()),
                                                outer_builder: OuterNodeBuilder::SdyReshard(
                                                    s_out.clone(),
                                                ),
                                                outer_ty: out_ty.clone(),
                                                outer_sharding: Some(o_sh.clone()),
                                            }),
                                        ));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            // 4. Binary elementwise reshard factoring:
            //    binop(SdyReshard(a, s_out), SdyReshard(b, s_out)) == SdyReshard(binop(a, b), s_out)
            //    when `a` and `b` share identical clean input sharding `s_in`.
            if let Some((btag, lhs, rhs)) = node.binary_parts() {
                if let Some(o_sh) = out_sh {
                    if is_clean_sharding(o_sh) {
                        let l_rep = egraph.find_readonly(lhs);
                        let r_rep = egraph.find_readonly(rhs);
                        let l_reshards: Vec<EClassId> = egraph
                            .classes
                            .get(&l_rep)
                            .map(|d| {
                                d.nodes
                                    .iter()
                                    .filter_map(|n| match n {
                                        ENodeOp::SdyReshard { input, sharding }
                                            if sharding == o_sh =>
                                        {
                                            Some(*input)
                                        }
                                        _ => None,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let r_reshards: Vec<EClassId> = egraph
                            .classes
                            .get(&r_rep)
                            .map(|d| {
                                d.nodes
                                    .iter()
                                    .filter_map(|n| match n {
                                        ENodeOp::SdyReshard { input, sharding }
                                            if sharding == o_sh =>
                                        {
                                            Some(*input)
                                        }
                                        _ => None,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();

                        for a in &l_reshards {
                            let Some((_, Some(a_sh))) = egraph.class_meta(*a) else {
                                continue;
                            };
                            if !is_clean_sharding(a_sh) || a_sh.mesh_name != o_sh.mesh_name {
                                continue;
                            }
                            for b in &r_reshards {
                                let Some((_, Some(b_sh))) = egraph.class_meta(*b) else {
                                    continue;
                                };
                                if a_sh == b_sh {
                                    actions.push(RewriteAction::AddIntermediateThenUnion(
                                        Box::new(IntermediateRewrite {
                                            target: cid,
                                            inter_node: ENodeOp::from_binary(btag, *a, *b),
                                            inter_ty: out_ty.clone(),
                                            inter_sharding: Some(a_sh.clone()),
                                            outer_builder: OuterNodeBuilder::SdyReshard(
                                                o_sh.clone(),
                                            ),
                                            outer_ty: out_ty.clone(),
                                            outer_sharding: Some(o_sh.clone()),
                                        }),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    actions
}

fn usize_to_u64(v: usize) -> Result<u64, IrError> {
    u64::try_from(v).map_err(|_| IrError::Core(CoreError::ShapeOverflow))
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
        None => usize_to_u64(ty.shape.checked_byte_len(ty.dtype)?),
    }
}

fn axes_ring_size(mesh: &SdyMesh, axes: &[String]) -> Result<u64, IrError> {
    let mut ring_size = 1u64;
    for ax in axes {
        let sz = mesh.axis_size(ax).ok_or_else(|| IrError::UnknownMeshAxis {
            mesh: mesh.name.clone(),
            axis: ax.clone(),
        })?;
        ring_size = ring_size
            .checked_mul(usize_to_u64(sz)?)
            .ok_or_else(|| IrError::MeshOverflow(mesh.name.clone()))?;
    }
    Ok(ring_size)
}

fn local_enode_cost(
    node: &ENodeOp,
    out_ty: &TensorType,
    out_sharding: Option<&TensorSharding>,
    egraph: &EGraph,
    meshes: &BTreeMap<&str, &SdyMesh>,
    config: &EGraphCostConfig,
) -> Result<u128, IrError> {
    if matches!(node, ENodeOp::Input { .. }) {
        return Ok(0);
    }

    let elems = usize_to_u64(out_ty.shape.checked_num_elements()?)?;
    let flops: u64 =
        match node {
            ENodeOp::Input { .. }
            | ENodeOp::Constant { .. }
            | ENodeOp::BroadcastInDim { .. }
            | ENodeOp::Reshape(_)
            | ENodeOp::Transpose { .. }
            | ENodeOp::Convert(_)
            | ENodeOp::SdyShardingConstraint { .. }
            | ENodeOp::SdyReshard { .. }
            | ENodeOp::SdyAllGather { .. } => 0,

            ENodeOp::Abs(_)
            | ENodeOp::Negate(_)
            | ENodeOp::Sqrt(_)
            | ENodeOp::Exponential(_)
            | ENodeOp::Log(_)
            | ENodeOp::Sine(_)
            | ENodeOp::Cosine(_)
            | ENodeOp::Tanh(_)
            | ENodeOp::Add(_, _)
            | ENodeOp::Subtract(_, _)
            | ENodeOp::Multiply(_, _)
            | ENodeOp::Divide(_, _)
            | ENodeOp::Maximum(_, _)
            | ENodeOp::Minimum(_, _) => elems,

            ENodeOp::DotGeneral {
                lhs,
                lhs_contracting_dims,
                ..
            } => {
                let lhs_ty =
                    egraph
                        .class_meta(*lhs)
                        .map(|(t, _)| t)
                        .ok_or_else(|| IrError::PassError {
                            pass: "egraph-equality-saturation",
                            message: "missing lhs e-class metadata".to_string(),
                        })?;
                let mut k_prod = 1u64;
                for &lc in lhs_contracting_dims {
                    k_prod = k_prod.saturating_mul(usize_to_u64(lhs_ty.dims()[lc])?);
                }
                2u64.saturating_mul(elems).saturating_mul(k_prod)
            }

            ENodeOp::Reduce { input, .. }
            | ENodeOp::SdyAllReduce { input, .. }
            | ENodeOp::SdyReduceScatter { input, .. } => {
                let in_ty = egraph.class_meta(*input).map(|(t, _)| t).ok_or_else(|| {
                    IrError::PassError {
                        pass: "egraph-equality-saturation",
                        message: "missing input e-class metadata".to_string(),
                    }
                })?;
                usize_to_u64(in_ty.shape.checked_num_elements()?)?
            }
        };

    let mut ici_bytes: u64 = 0;
    let mut reshard_penalty: u64 = 0;
    match node {
        ENodeOp::SdyReshard { input, sharding } => {
            reshard_penalty = config.reshard_op_penalty;
            let in_sh = egraph.class_meta(*input).and_then(|(_, s)| s);
            if in_sh != Some(sharding) {
                ici_bytes = shard_bytes_for(out_ty, Some(sharding), meshes)?;
            }
        }
        ENodeOp::SdyAllReduce { axes, .. } => {
            if let Some(out_s) = out_sharding {
                if let Some(mesh) = meshes.get(out_s.mesh_name.as_str()).copied() {
                    let ring = axes_ring_size(mesh, axes)?;
                    let shard_bytes = shard_bytes_for(out_ty, Some(out_s), meshes)?;
                    if ring > 1 {
                        ici_bytes =
                            2u64.saturating_mul(ring - 1).saturating_mul(shard_bytes) / ring;
                    }
                }
            }
        }
        ENodeOp::SdyAllGather { input, axes, .. } => {
            if let Some((in_ty, Some(in_s))) = egraph.class_meta(*input) {
                if let Some(mesh) = meshes.get(in_s.mesh_name.as_str()).copied() {
                    let ring = axes_ring_size(mesh, axes)?;
                    let in_shard = shard_bytes_for(in_ty, Some(in_s), meshes)?;
                    if ring > 1 {
                        ici_bytes = in_shard.saturating_mul(ring - 1);
                    }
                }
            }
        }
        ENodeOp::SdyReduceScatter { axes, .. } => {
            if let Some(out_s) = out_sharding {
                if let Some(mesh) = meshes.get(out_s.mesh_name.as_str()).copied() {
                    let ring = axes_ring_size(mesh, axes)?;
                    let out_shard = shard_bytes_for(out_ty, Some(out_s), meshes)?;
                    if ring > 1 {
                        ici_bytes = out_shard.saturating_mul(ring - 1);
                    }
                }
            }
        }
        _ => {}
    }

    let op_base = u128::from(config.op_weight.max(1));
    let total = op_base
        .saturating_add(u128::from(ici_bytes).saturating_mul(u128::from(config.ici_byte_weight)))
        .saturating_add(u128::from(reshard_penalty))
        .saturating_add(u128::from(flops).saturating_mul(u128::from(config.flop_weight)));
    Ok(total)
}

fn extract_module(
    source: &Module,
    egraph: &mut EGraph,
    output_classes: &[EClassId],
    meshes: &BTreeMap<&str, &SdyMesh>,
    config: &EGraphCostConfig,
) -> Result<Module, IrError> {
    egraph.rebuild();

    // Bottom-up fixed-point extraction: every non-Input node has local_cost >= 1,
    // so minimum-cost derivation trees are provably acyclic.
    let mut best: BTreeMap<EClassId, (u128, ENodeOp)> = BTreeMap::new();

    loop {
        let mut improved = false;
        for (&cid, cdata) in &egraph.classes {
            for node in &cdata.nodes {
                let children = node.children();
                let mut child_sum: u128 = 0;
                let mut all_ready = true;
                for ch in children {
                    let ch_rep = egraph.find_readonly(ch);
                    if ch_rep == cid {
                        all_ready = false;
                        break;
                    }
                    if let Some((ch_cost, _)) = best.get(&ch_rep) {
                        child_sum = child_sum.saturating_add(*ch_cost);
                    } else {
                        all_ready = false;
                        break;
                    }
                }
                if !all_ready {
                    continue;
                }

                let local = local_enode_cost(
                    node,
                    &cdata.ty,
                    cdata.sharding.as_ref(),
                    egraph,
                    meshes,
                    config,
                )?;
                let cand_cost = child_sum.saturating_add(local);

                let should_update = match best.get(&cid) {
                    None => true,
                    Some((prev_cost, prev_node)) => {
                        cand_cost < *prev_cost || (cand_cost == *prev_cost && node < prev_node)
                    }
                };
                if should_update {
                    best.insert(cid, (cand_cost, node.clone()));
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Reconstruct minimal DAG in deterministic topological order with automatic CSE & DCE.
    let mut next_id = source
        .inputs
        .iter()
        .map(|a| a.id.0)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    let mut emitted_map: BTreeMap<EClassId, ValueId> = BTreeMap::new();
    let mut visiting: BTreeSet<EClassId> = BTreeSet::new();
    let mut new_ops: Vec<Operation> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn emit_class(
        cid: EClassId,
        egraph: &EGraph,
        best: &BTreeMap<EClassId, (u128, ENodeOp)>,
        emitted_map: &mut BTreeMap<EClassId, ValueId>,
        visiting: &mut BTreeSet<EClassId>,
        new_ops: &mut Vec<Operation>,
        next_id: &mut usize,
    ) -> Result<ValueId, IrError> {
        let rep = egraph.find_readonly(cid);
        if let Some(&val_id) = emitted_map.get(&rep) {
            return Ok(val_id);
        }
        if !visiting.insert(rep) {
            return Err(IrError::PassError {
                pass: "egraph-equality-saturation",
                message: "cycle detected during e-graph extraction".to_string(),
            });
        }
        let (_, chosen) = best.get(&rep).ok_or_else(|| IrError::PassError {
            pass: "egraph-equality-saturation",
            message: format!("no extractable node for e-class {}", rep.0),
        })?;
        let cdata = egraph.classes.get(&rep).ok_or_else(|| IrError::PassError {
            pass: "egraph-equality-saturation",
            message: format!("missing e-class {}", rep.0),
        })?;

        let result_id = match chosen {
            ENodeOp::Input { id } => *id,
            _ => {
                for ch in chosen.children() {
                    emit_class(ch, egraph, best, emitted_map, visiting, new_ops, next_id)?;
                }
                let op_kind = chosen
                    .to_op_kind(&|c| emitted_map[&egraph.find_readonly(c)])
                    .ok_or_else(|| IrError::PassError {
                        pass: "egraph-equality-saturation",
                        message: "unexpected input node during op reconstruction".to_string(),
                    })?;
                let id = ValueId(*next_id);
                *next_id = next_id.checked_add(1).ok_or(IrError::ValueIdOverflow)?;
                new_ops.push(Operation {
                    result: id,
                    op: op_kind,
                    ty: cdata.ty.clone(),
                    sharding: cdata.sharding.clone(),
                });
                id
            }
        };

        visiting.remove(&rep);
        emitted_map.insert(rep, result_id);
        Ok(result_id)
    }

    let mut new_outputs = Vec::with_capacity(output_classes.len());
    for &out_c in output_classes {
        let out_val = emit_class(
            out_c,
            egraph,
            &best,
            &mut emitted_map,
            &mut visiting,
            &mut new_ops,
            &mut next_id,
        )?;
        new_outputs.push(out_val);
    }

    Ok(Module {
        name: source.name.clone(),
        meshes: source.meshes.clone(),
        inputs: source.inputs.clone(),
        ops: new_ops,
        outputs: new_outputs,
    })
}

#[cfg(test)]
mod tests {
    use xlaxiom_core::{DType, SplitMix64};

    use super::{EGraphCostConfig, EGraphOptimizerPass};
    use crate::cost::estimate_module_cost;
    use crate::interp::{compare_outputs, eval_reference, eval_spmd, TensorValue};
    use crate::ir::{
        DimSharding, LiteralData, MeshAxis, ModuleBuilder, OpKind, SdyMesh, TensorSharding,
        TensorType,
    };
    use crate::mlir::{emit_mlir, parse_mlir};
    use crate::passes::CompilerPass;

    #[test]
    fn egraph_ieee754_sound_identities_preserve_neg_zero_nan_and_subnormals() {
        let mut b = ModuleBuilder::new("egraph_ieee754");
        let ty = TensorType::from_dims(vec![8], DType::F32).unwrap();
        let x = b.add_input(ty.clone(), None);
        let pos_zero = b.add_op(
            OpKind::Constant {
                value: LiteralData::F32(vec![0x0000_0000; 8]),
            },
            ty.clone(),
            None,
        );
        let neg_zero = b.add_op(
            OpKind::Constant {
                value: LiteralData::F32(vec![0x8000_0000; 8]),
            },
            ty.clone(),
            None,
        );
        let one = b.add_op(
            OpKind::Constant {
                value: LiteralData::F32(vec![1.0_f32.to_bits(); 8]),
            },
            ty.clone(),
            None,
        );

        // Sound identities that MUST fold:
        // x + -0.0 -> x, x - +0.0 -> x, -(-x) -> x, abs(abs(x)) -> abs(x), abs(-x) -> abs(x)
        let add_nz = b.add_op(
            OpKind::Add {
                lhs: x,
                rhs: neg_zero,
            },
            ty.clone(),
            None,
        );
        let sub_pz = b.add_op(
            OpKind::Subtract {
                lhs: add_nz,
                rhs: pos_zero,
            },
            ty.clone(),
            None,
        );
        let mul_one = b.add_op(
            OpKind::Multiply {
                lhs: one,
                rhs: sub_pz,
            },
            ty.clone(),
            None,
        );
        let n1 = b.add_op(OpKind::Negate { input: mul_one }, ty.clone(), None);
        let n2 = b.add_op(OpKind::Negate { input: n1 }, ty.clone(), None);

        let a1 = b.add_op(OpKind::Abs { input: n1 }, ty.clone(), None);
        let a2 = b.add_op(OpKind::Abs { input: a1 }, ty.clone(), None);

        // Unsound fast-math candidate that MUST NOT fold: x + +0.0
        let add_pz = b.add_op(
            OpKind::Add {
                lhs: x,
                rhs: pos_zero,
            },
            ty,
            None,
        );

        let module = b.finish(vec![n2, a2, add_pz]);
        let pass = EGraphOptimizerPass::new();
        let (opt, stats) = pass.run_with_stats(&module).unwrap();
        assert!(stats.saturated);
        assert!(stats.rewrites_applied > 0);

        // Output 0 (`n2`) must collapse directly to input `%arg0`!
        assert_eq!(opt.outputs[0], x);
        // `add_pz` (x + +0.0) MUST remain in ops so -0.0 + +0.0 == +0.0.
        assert!(opt.ops.iter().any(|op| matches!(op.op, OpKind::Add { .. })));
        // `abs(abs(-x))` folds to a single `abs(x)`!
        assert_eq!(
            opt.ops
                .iter()
                .filter(|op| matches!(op.op, OpKind::Abs { .. }))
                .count(),
            1
        );

        let edge_bits: Vec<u32> = vec![
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_1234, // qNaN
            0x7f80_0001, // sNaN
        ];
        let inputs = [TensorValue::from_f32_bits(vec![8], edge_bits).unwrap()];
        let ref_orig = eval_reference(&module, &inputs).unwrap();
        let ref_opt = eval_reference(&opt, &inputs).unwrap();
        compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
        assert_eq!(ref_opt[0].as_f32_bits().unwrap()[1], 0x8000_0000); // -0.0 preserved
        assert_eq!(ref_opt[2].as_f32_bits().unwrap()[1], 0x0000_0000); // -0.0 + +0.0 == +0.0
    }

    #[test]
    fn egraph_coalesces_multihop_shardy_reshards_and_strictly_reduces_ici_bytes() {
        let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 4)]);
        let mut b = ModuleBuilder::new("shardy_reshard_chain");
        b.add_mesh(mesh);

        let ty = TensorType::from_dims(vec![8, 16], DType::F32).unwrap();
        let s_xy = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::closed(vec!["y".to_string()]),
            ],
        );
        let s_x = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::replicated(),
            ],
        );
        let s_y = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::replicated(),
                DimSharding::closed(vec!["y".to_string()]),
            ],
        );
        let s_rep = TensorSharding::replicated("mesh", 2);

        let a = b.add_input(ty.clone(), Some(s_xy.clone()));
        let b_in = b.add_input(ty.clone(), Some(s_xy.clone()));

        // Multi-hop chain: s_xy -> s_rep -> s_x -> s_y
        let r1 = b.add_op(
            OpKind::SdyReshard {
                input: a,
                sharding: s_rep.clone(),
            },
            ty.clone(),
            Some(s_rep.clone()),
        );
        let r2 = b.add_op(
            OpKind::SdyReshard {
                input: r1,
                sharding: s_x.clone(),
            },
            ty.clone(),
            Some(s_x.clone()),
        );
        let r3 = b.add_op(
            OpKind::SdyReshard {
                input: r2,
                sharding: s_y.clone(),
            },
            ty.clone(),
            Some(s_y.clone()),
        );

        // Second input resharded through s_rep -> s_y, then added and resharded back to s_xy!
        let rb1 = b.add_op(
            OpKind::SdyReshard {
                input: b_in,
                sharding: s_rep.clone(),
            },
            ty.clone(),
            Some(s_rep),
        );
        let rb2 = b.add_op(
            OpKind::SdyReshard {
                input: rb1,
                sharding: s_y.clone(),
            },
            ty.clone(),
            Some(s_y.clone()),
        );
        let sum = b.add_op(OpKind::Add { lhs: r3, rhs: rb2 }, ty.clone(), Some(s_y));
        let back = b.add_op(
            OpKind::SdyReshard {
                input: sum,
                sharding: s_xy.clone(),
            },
            ty,
            Some(s_xy),
        );
        let module = b.finish(vec![back]);

        let cost_before = estimate_module_cost(&module).unwrap();
        assert_eq!(cost_before.reshard_count, 6);
        assert!(cost_before.collective_ici_bytes > 0);

        let pass = EGraphOptimizerPass::new();
        let opt = pass.run(&module).unwrap();
        let cost_after = estimate_module_cost(&opt).unwrap();

        // Binary reshard factoring + multi-hop coalescing + identity reshard elimination
        // collapses the ENTIRE 6-reshard chain to 0 reshards (`add(a, b_in)` directly on `s_xy`)!
        assert_eq!(cost_after.reshard_count, 0);
        assert_eq!(cost_after.collective_ici_bytes, 0);
        assert!(cost_after.reshard_count < cost_before.reshard_count);
        assert!(cost_after.collective_ici_bytes < cost_before.collective_ici_bytes);

        // Verify bit-exact 0-ULP equivalence across reference & multi-device SPMD.
        let vals_a: Vec<f32> = (0..128).map(|i| (i as f32) * 0.25 - 16.0).collect();
        let vals_b: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.125 + 4.0).collect();
        let inputs = [
            TensorValue::from_f32(vec![8, 16], vals_a).unwrap(),
            TensorValue::from_f32(vec![8, 16], vals_b).unwrap(),
        ];
        let ref_orig = eval_reference(&module, &inputs).unwrap();
        let ref_opt = eval_reference(&opt, &inputs).unwrap();
        let spmd_opt = eval_spmd(&opt, &inputs).unwrap();
        assert!(!spmd_opt.has_unreduced_output);
        assert!(!spmd_opt.has_replica_divergence);
        compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
        compare_outputs(&ref_opt, &spmd_opt.global_outputs, 0, true).unwrap();
    }

    #[test]
    fn egraph_commutes_transpose_and_elementwise_to_cancel_roundtrip() {
        let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2), MeshAxis::new("y", 2)]);
        let mut b = ModuleBuilder::new("transpose_elem_commute");
        b.add_mesh(mesh);

        let ty_ab = TensorType::from_dims(vec![4, 6], DType::F32).unwrap();
        let ty_ba = TensorType::from_dims(vec![6, 4], DType::F32).unwrap();
        let sh_ab = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::closed(vec!["y".to_string()]),
            ],
        );
        let sh_ba = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["y".to_string()]),
                DimSharding::closed(vec!["x".to_string()]),
            ],
        );

        let x = b.add_input(ty_ab.clone(), Some(sh_ab.clone()));
        let t1 = b.add_op(
            OpKind::Transpose {
                input: x,
                permutation: vec![1, 0],
            },
            ty_ba.clone(),
            Some(sh_ba.clone()),
        );
        let neg = b.add_op(OpKind::Negate { input: t1 }, ty_ba, Some(sh_ba));
        let t2 = b.add_op(
            OpKind::Transpose {
                input: neg,
                permutation: vec![1, 0],
            },
            ty_ab,
            Some(sh_ab),
        );
        let module = b.finish(vec![t2]);

        let opt = EGraphOptimizerPass::new().run(&module).unwrap();
        assert_eq!(opt.ops.len(), 1);
        assert!(matches!(opt.ops[0].op, OpKind::Negate { .. }));

        let vals: Vec<f32> = (0..24).map(|i| (i as f32) - 12.0).collect();
        let inputs = [TensorValue::from_f32(vec![4, 6], vals).unwrap()];
        let ref_orig = eval_reference(&module, &inputs).unwrap();
        let ref_opt = eval_reference(&opt, &inputs).unwrap();
        let spmd_opt = eval_spmd(&opt, &inputs).unwrap();
        compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
        compare_outputs(&ref_opt, &spmd_opt.global_outputs, 0, true).unwrap();
    }

    #[test]
    fn egraph_prefers_reshard_on_narrower_dtype_after_convert() {
        let mesh = SdyMesh::new("mesh", vec![MeshAxis::new("x", 2)]);
        let mut b = ModuleBuilder::new("convert_reshard_ici");
        b.add_mesh(mesh);

        let ty_f32 = TensorType::from_dims(vec![8, 8], DType::F32).unwrap();
        let ty_f16 = TensorType::from_dims(vec![8, 8], DType::F16).unwrap();
        let s_x = TensorSharding::new(
            "mesh",
            vec![
                DimSharding::closed(vec!["x".to_string()]),
                DimSharding::replicated(),
            ],
        );
        let s_rep = TensorSharding::replicated("mesh", 2);

        let x = b.add_input(ty_f32.clone(), Some(s_x));
        // Resharding F32 (256 bytes) before Convert -> F16 (128 bytes):
        let r = b.add_op(
            OpKind::SdyReshard {
                input: x,
                sharding: s_rep.clone(),
            },
            ty_f32,
            Some(s_rep.clone()),
        );
        let c = b.add_op(OpKind::Convert { input: r }, ty_f16, Some(s_rep));
        let module = b.finish(vec![c]);

        let before = estimate_module_cost(&module).unwrap();
        let opt = EGraphOptimizerPass::new().run(&module).unwrap();
        let after = estimate_module_cost(&opt).unwrap();

        assert_eq!(before.collective_ici_bytes, 256);
        assert_eq!(after.collective_ici_bytes, 128);
        assert!(after.collective_ici_bytes < before.collective_ici_bytes);

        let vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5 - 16.0).collect();
        let inputs = [TensorValue::from_f32(vec![8, 8], vals).unwrap()];
        let ref_orig = eval_reference(&module, &inputs).unwrap();
        let ref_opt = eval_reference(&opt, &inputs).unwrap();
        let spmd_opt = eval_spmd(&opt, &inputs).unwrap();
        compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap();
        compare_outputs(&ref_opt, &spmd_opt.global_outputs, 0, true).unwrap();
    }

    #[test]
    fn egraph_1200_seeded_dags_zero_ulp_equivalence_and_determinism() {
        let mut rng = SplitMix64::new(0xE6A9_3400_584C_4178);
        let pass = EGraphOptimizerPass::with_config(EGraphCostConfig::default());

        let edge_pool: [u32; 12] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4020_0000, // 2.5
            0xc050_0000, // -3.25
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
            0x7f80_0001, // sNaN
        ];

        for seed_idx in 0..1200usize {
            let mut b = ModuleBuilder::new(format!("egraph_dag_{seed_idx}"));
            let ty = TensorType::from_dims(vec![4], DType::F32).unwrap();
            let x = b.add_input(ty.clone(), None);
            let y = b.add_input(ty.clone(), None);

            let nz = b.add_op(
                OpKind::Constant {
                    value: LiteralData::F32(vec![0x8000_0000; 4]),
                },
                ty.clone(),
                None,
            );
            let pz = b.add_op(
                OpKind::Constant {
                    value: LiteralData::F32(vec![0x0000_0000; 4]),
                },
                ty.clone(),
                None,
            );
            let one = b.add_op(
                OpKind::Constant {
                    value: LiteralData::F32(vec![1.0_f32.to_bits(); 4]),
                },
                ty.clone(),
                None,
            );

            let mut vals = vec![x, y];
            let op_count = 4 + (rng.next_u64() as usize % 8);
            for _ in 0..op_count {
                let lhs = vals[rng.next_u64() as usize % vals.len()];
                let rhs = vals[rng.next_u64() as usize % vals.len()];
                let op = match rng.next_u64() % 11 {
                    0 => OpKind::Add { lhs, rhs: nz },
                    1 => OpKind::Add { lhs, rhs: pz },
                    2 => OpKind::Subtract { lhs, rhs: pz },
                    3 => OpKind::Multiply { lhs, rhs: one },
                    4 => OpKind::Divide { lhs, rhs: one },
                    5 => OpKind::Negate { input: lhs },
                    6 => OpKind::Abs { input: lhs },
                    7 => OpKind::Add { lhs, rhs },
                    8 => OpKind::Multiply { lhs, rhs },
                    9 => OpKind::Maximum { lhs, rhs },
                    _ => OpKind::Minimum { lhs, rhs },
                };
                let res = b.add_op(op, ty.clone(), None);
                vals.push(res);
            }
            let out = *vals.last().unwrap();
            let module = b.finish(vec![out]);

            let opt1 = pass.run(&module).unwrap();
            let opt2 = pass.run(&module).unwrap();
            assert_eq!(emit_mlir(&opt1), emit_mlir(&opt2));
            assert_eq!(
                emit_mlir(&parse_mlir(&emit_mlir(&opt1)).unwrap()),
                emit_mlir(&opt1)
            );

            let x_bits: Vec<u32> = (0..4)
                .map(|_| edge_pool[rng.next_u64() as usize % edge_pool.len()])
                .collect();
            let y_bits: Vec<u32> = (0..4)
                .map(|_| edge_pool[rng.next_u64() as usize % edge_pool.len()])
                .collect();
            let inputs = [
                TensorValue::from_f32_bits(vec![4], x_bits).unwrap(),
                TensorValue::from_f32_bits(vec![4], y_bits).unwrap(),
            ];

            let ref_orig = eval_reference(&module, &inputs).unwrap();
            let ref_opt = eval_reference(&opt1, &inputs).unwrap();
            compare_outputs(&ref_orig, &ref_opt, 0, true).unwrap_or_else(|e| {
                panic!("egraph DAG {seed_idx} violated 0-ULP equivalence: {e}")
            });
        }
    }
}
