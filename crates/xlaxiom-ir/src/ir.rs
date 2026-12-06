// SPDX-License-Identifier: Apache-2.0

//! Typed StableHLO + OpenXLA Shardy SSA IR types and IEEE-754 binary16 conversions.

use std::collections::BTreeSet;
use std::fmt;

use xlaxiom_core::{DType, Shape};

use crate::error::IrError;

/// Static single-assignment value identifier within a [`Module`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub usize);

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%v{}", self.0)
    }
}

/// Static ranked tensor type combining a positive-dimension [`Shape`] and [`DType`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorType {
    /// Validated tensor shape (`[]` for 0-D scalar).
    pub shape: Shape,
    /// Scalar element type.
    pub dtype: DType,
}

impl TensorType {
    /// Constructs a `TensorType` from a validated [`Shape`] and [`DType`].
    #[must_use]
    pub fn new(shape: Shape, dtype: DType) -> Self {
        Self { shape, dtype }
    }

    /// Constructs a `TensorType` from raw dimension sizes and [`DType`].
    pub fn from_dims(dims: Vec<usize>, dtype: DType) -> Result<Self, IrError> {
        Ok(Self {
            shape: Shape::new(dims)?,
            dtype,
        })
    }

    /// Constructs a 0-D scalar `TensorType`.
    #[must_use]
    pub fn scalar(dtype: DType) -> Self {
        Self {
            shape: Shape::scalar(),
            dtype,
        }
    }

    /// Tensor rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tensor<")?;
        for dim in self.shape.dims() {
            write!(f, "{dim}x")?;
        }
        write!(f, "{}>", self.dtype.mlir_name())
    }
}

/// One named axis of an OpenXLA Shardy device mesh.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshAxis {
    /// Axis identifier (e.g. `"x"`, `"y"`).
    pub name: String,
    /// Axis extent (`>= 1`).
    pub size: usize,
}

impl MeshAxis {
    /// Constructs a [`MeshAxis`].
    #[must_use]
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        Self {
            name: name.into(),
            size,
        }
    }
}

/// Named N-dimensional OpenXLA Shardy logical device mesh (`sdy.mesh`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SdyMesh {
    /// Mesh symbol name (without leading `@`).
    pub name: String,
    /// Ordered list of mesh axes.
    pub axes: Vec<MeshAxis>,
}

impl SdyMesh {
    /// Constructs a [`SdyMesh`].
    #[must_use]
    pub fn new(name: impl Into<String>, axes: Vec<MeshAxis>) -> Self {
        Self {
            name: name.into(),
            axes,
        }
    }

    /// Checked total number of devices in the mesh (`1` if empty).
    pub fn total_devices(&self) -> Result<usize, IrError> {
        let mut total = 1usize;
        for ax in &self.axes {
            if ax.size == 0 {
                return Err(IrError::InvalidMeshAxisSize {
                    mesh: self.name.clone(),
                    axis: ax.name.clone(),
                    size: 0,
                });
            }
            total = total
                .checked_mul(ax.size)
                .ok_or_else(|| IrError::MeshOverflow(self.name.clone()))?;
        }
        Ok(total)
    }

    /// Finds an axis index and definition by name.
    #[must_use]
    pub fn axis(&self, name: &str) -> Option<(usize, &MeshAxis)> {
        self.axes.iter().enumerate().find(|(_, ax)| ax.name == name)
    }

    /// Returns the size of the named axis if present.
    #[must_use]
    pub fn axis_size(&self, name: &str) -> Option<usize> {
        self.axis(name).map(|(_, ax)| ax.size)
    }

    /// Converts a linear row-major device index into mesh coordinates across `self.axes`.
    #[must_use]
    pub fn device_coords(&self, device_id: usize) -> Option<Vec<usize>> {
        let total = self.total_devices().ok()?;
        if device_id >= total {
            return None;
        }
        let mut coords = vec![0usize; self.axes.len()];
        let mut rem = device_id;
        for idx in (0..self.axes.len()).rev() {
            let sz = self.axes[idx].size;
            coords[idx] = rem % sz;
            rem /= sz;
        }
        Some(coords)
    }
}

/// Sharding specification for a single tensor dimension in OpenXLA Shardy.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DimSharding {
    /// Ordered mesh axes sharding this dimension (most-major first).
    pub axes: Vec<String>,
    /// Whether further propagation into this dimension is closed (`true` = closed, `false` = open `?`).
    pub is_closed: bool,
}

impl DimSharding {
    /// Closed dimension sharding along `axes` (`{}` when empty).
    #[must_use]
    pub fn closed(axes: Vec<String>) -> Self {
        Self {
            axes,
            is_closed: true,
        }
    }

    /// Open dimension sharding along `axes` (`{?}` when empty).
    #[must_use]
    pub fn open(axes: Vec<String>) -> Self {
        Self {
            axes,
            is_closed: false,
        }
    }

    /// Closed replicated dimension (`{}`).
    #[must_use]
    pub fn replicated() -> Self {
        Self {
            axes: Vec::new(),
            is_closed: true,
        }
    }

    /// Open unsharded dimension (`{?}`).
    #[must_use]
    pub fn open_empty() -> Self {
        Self {
            axes: Vec::new(),
            is_closed: false,
        }
    }

    /// Computes the product of mesh axis sizes for this dimension.
    pub fn factor(&self, mesh: &SdyMesh) -> Result<usize, IrError> {
        let mut factor = 1usize;
        for ax in &self.axes {
            let sz = mesh
                .axis_size(ax)
                .ok_or_else(|| IrError::UnknownMeshAxis {
                    mesh: mesh.name.clone(),
                    axis: ax.clone(),
                })?;
            factor = factor
                .checked_mul(sz)
                .ok_or_else(|| IrError::MeshOverflow(mesh.name.clone()))?;
        }
        Ok(factor)
    }
}

/// OpenXLA Shardy tensor sharding attribute (`#sdy.sharding<...>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSharding {
    /// Name of the referenced [`SdyMesh`].
    pub mesh_name: String,
    /// Per-dimension sharding specs (length must equal tensor rank).
    pub dim_shardings: Vec<DimSharding>,
    /// Axes explicitly marked as replicated (`replicated={...}`).
    pub replicated_axes: Vec<String>,
    /// Axes holding unreduced partial contributions (`unreduced={...}`).
    pub unreduced_axes: Vec<String>,
}

impl TensorSharding {
    /// Constructs a [`TensorSharding`] with empty `replicated_axes` and `unreduced_axes`.
    #[must_use]
    pub fn new(mesh_name: impl Into<String>, dim_shardings: Vec<DimSharding>) -> Self {
        Self {
            mesh_name: mesh_name.into(),
            dim_shardings,
            replicated_axes: Vec::new(),
            unreduced_axes: Vec::new(),
        }
    }

    /// Constructs a closed fully-replicated sharding for a tensor of `rank`.
    #[must_use]
    pub fn replicated(mesh_name: impl Into<String>, rank: usize) -> Self {
        Self {
            mesh_name: mesh_name.into(),
            dim_shardings: vec![DimSharding::replicated(); rank],
            replicated_axes: Vec::new(),
            unreduced_axes: Vec::new(),
        }
    }

    /// Constructs an open empty sharding for a tensor of `rank`.
    #[must_use]
    pub fn open(mesh_name: impl Into<String>, rank: usize) -> Self {
        Self {
            mesh_name: mesh_name.into(),
            dim_shardings: vec![DimSharding::open_empty(); rank],
            replicated_axes: Vec::new(),
            unreduced_axes: Vec::new(),
        }
    }

    /// Sets `replicated_axes`.
    #[must_use]
    pub fn with_replicated_axes(mut self, axes: Vec<String>) -> Self {
        self.replicated_axes = axes;
        self
    }

    /// Sets `unreduced_axes`.
    #[must_use]
    pub fn with_unreduced_axes(mut self, axes: Vec<String>) -> Self {
        self.unreduced_axes = axes;
        self
    }

    /// Returns the set of mesh axis names referenced anywhere in this sharding.
    #[must_use]
    pub fn used_axes(&self) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for dim in &self.dim_shardings {
            for ax in &dim.axes {
                set.insert(ax.clone());
            }
        }
        for ax in &self.replicated_axes {
            set.insert(ax.clone());
        }
        for ax in &self.unreduced_axes {
            set.insert(ax.clone());
        }
        set
    }

    /// Returns the set of mesh axes currently sharding tensor dimensions.
    #[must_use]
    pub fn dim_axes(&self) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for dim in &self.dim_shardings {
            for ax in &dim.axes {
                set.insert(ax.clone());
            }
        }
        set
    }

    /// Computes the local per-device tensor shape given `global_shape` and `mesh`.
    pub fn local_shape(&self, global_shape: &Shape, mesh: &SdyMesh) -> Result<Shape, IrError> {
        if self.dim_shardings.len() != global_shape.rank() {
            return Err(IrError::ShardingRankMismatch {
                expected: global_shape.rank(),
                actual: self.dim_shardings.len(),
            });
        }
        let mut local_dims = Vec::with_capacity(global_shape.rank());
        for (dim_idx, (&size, dim_sharding)) in global_shape
            .dims()
            .iter()
            .zip(&self.dim_shardings)
            .enumerate()
        {
            let factor = dim_sharding.factor(mesh)?;
            if factor == 0 || size % factor != 0 {
                return Err(IrError::DimensionNotDivisible {
                    dim: dim_idx,
                    size,
                    factor,
                });
            }
            local_dims.push(size / factor);
        }
        Ok(Shape::new(local_dims)?)
    }
}

/// Bit-exact constant tensor storage in row-major order.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LiteralData {
    /// IEEE-754 binary16 raw bits (`u16`).
    F16(Vec<u16>),
    /// BFloat16 raw bits (`u16`).
    BF16(Vec<u16>),
    /// IEEE-754 binary32 raw bits (`u32`).
    F32(Vec<u32>),
    /// IEEE-754 binary64 raw bits (`u64`).
    F64(Vec<u64>),
    /// Signed 32-bit integer elements.
    I32(Vec<i32>),
    /// Signed 64-bit integer elements.
    I64(Vec<i64>),
    /// Boolean elements encoded as `0` or `1`.
    Bool(Vec<u8>),
}

impl LiteralData {
    /// Element [`DType`] stored in this literal.
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
        }
    }

    /// Number of scalar elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F16(v) | Self::BF16(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Builds `LiteralData::F32` preserving exact IEEE-754 bit patterns.
    #[must_use]
    pub fn from_f32_slice(values: &[f32]) -> Self {
        Self::F32(values.iter().map(|v| v.to_bits()).collect())
    }

    /// Builds `LiteralData::F64` preserving exact IEEE-754 bit patterns.
    #[must_use]
    pub fn from_f64_slice(values: &[f64]) -> Self {
        Self::F64(values.iter().map(|v| v.to_bits()).collect())
    }

    /// Returns `true` if every element is exact `+0.0` (for float dtypes).
    #[must_use]
    pub fn is_splat_pos_zero(&self) -> bool {
        match self {
            Self::F16(v) | Self::BF16(v) => !v.is_empty() && v.iter().all(|&b| b == 0x0000),
            Self::F32(v) => !v.is_empty() && v.iter().all(|&b| b == 0x0000_0000),
            Self::F64(v) => !v.is_empty() && v.iter().all(|&b| b == 0x0000_0000_0000_0000),
            Self::I32(_) | Self::I64(_) | Self::Bool(_) => false,
        }
    }

    /// Returns `true` if every element is exact `-0.0` (for float dtypes).
    #[must_use]
    pub fn is_splat_neg_zero(&self) -> bool {
        match self {
            Self::F16(v) | Self::BF16(v) => !v.is_empty() && v.iter().all(|&b| b == 0x8000),
            Self::F32(v) => !v.is_empty() && v.iter().all(|&b| b == 0x8000_0000),
            Self::F64(v) => !v.is_empty() && v.iter().all(|&b| b == 0x8000_0000_0000_0000),
            Self::I32(_) | Self::I64(_) | Self::Bool(_) => false,
        }
    }

    /// Returns `true` if every element is integer `0`.
    #[must_use]
    pub fn is_splat_int_zero(&self) -> bool {
        match self {
            Self::I32(v) => !v.is_empty() && v.iter().all(|&x| x == 0),
            Self::I64(v) => !v.is_empty() && v.iter().all(|&x| x == 0),
            _ => false,
        }
    }

    /// Returns `true` if every element is `+1.0` (floats) or `1` (integers).
    #[must_use]
    pub fn is_splat_one(&self) -> bool {
        match self {
            Self::F16(v) => !v.is_empty() && v.iter().all(|&b| b == 0x3c00),
            Self::BF16(v) => !v.is_empty() && v.iter().all(|&b| b == 0x3f80),
            Self::F32(v) => !v.is_empty() && v.iter().all(|&b| b == 1.0_f32.to_bits()),
            Self::F64(v) => !v.is_empty() && v.iter().all(|&b| b == 1.0_f64.to_bits()),
            Self::I32(v) => !v.is_empty() && v.iter().all(|&x| x == 1),
            Self::I64(v) => !v.is_empty() && v.iter().all(|&x| x == 1),
            Self::Bool(_) => false,
        }
    }
}

/// Associative reduction combiner supported by `stablehlo.reduce` and Shardy collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReduceKind {
    /// Addition (`stablehlo.add`).
    Add,
    /// Multiplication (`stablehlo.multiply`).
    Multiply,
    /// IEEE-754 / integer maximum (`stablehlo.maximum`).
    Maximum,
    /// IEEE-754 / integer minimum (`stablehlo.minimum`).
    Minimum,
}

impl ReduceKind {
    /// Canonical StableHLO reducer op mnemonic.
    #[must_use]
    pub const fn mlir_op_name(self) -> &'static str {
        match self {
            Self::Add => "stablehlo.add",
            Self::Multiply => "stablehlo.multiply",
            Self::Maximum => "stablehlo.maximum",
            Self::Minimum => "stablehlo.minimum",
        }
    }

    /// Canonical short name used in Shardy collective ops.
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Multiply => "multiply",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
        }
    }

    /// Parses a short reduction kind name.
    #[must_use]
    pub fn from_short_name(name: &str) -> Option<Self> {
        match name {
            "add" => Some(Self::Add),
            "multiply" => Some(Self::Multiply),
            "maximum" => Some(Self::Maximum),
            "minimum" => Some(Self::Minimum),
            _ => None,
        }
    }
}

/// StableHLO and OpenXLA Shardy operation variants.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpKind {
    /// `stablehlo.constant`
    Constant {
        /// Bit-exact constant payload.
        value: LiteralData,
    },
    /// `stablehlo.abs`
    Abs {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.negate`
    Negate {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.sqrt`
    Sqrt {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.exponential`
    Exponential {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.log`
    Log {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.sine`
    Sine {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.cosine`
    Cosine {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.tanh`
    Tanh {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.convert`
    Convert {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.add`
    Add {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// `stablehlo.subtract`
    Subtract {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// `stablehlo.multiply`
    Multiply {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// `stablehlo.divide`
    Divide {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// `stablehlo.maximum`
    Maximum {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// `stablehlo.minimum`
    Minimum {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// `stablehlo.broadcast_in_dim`
    BroadcastInDim {
        /// Input value.
        input: ValueId,
        /// Target dimensions into which each input axis maps.
        broadcast_dimensions: Vec<usize>,
    },
    /// `stablehlo.reshape`
    Reshape {
        /// Input value.
        input: ValueId,
    },
    /// `stablehlo.transpose`
    Transpose {
        /// Input value.
        input: ValueId,
        /// Axis permutation (`output_dim[i] = input_dim[permutation[i]]`).
        permutation: Vec<usize>,
    },
    /// `stablehlo.dot_general`
    DotGeneral {
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
        /// Batching dimensions for `lhs`.
        lhs_batching_dims: Vec<usize>,
        /// Batching dimensions for `rhs`.
        rhs_batching_dims: Vec<usize>,
        /// Contracting dimensions for `lhs`.
        lhs_contracting_dims: Vec<usize>,
        /// Contracting dimensions for `rhs`.
        rhs_contracting_dims: Vec<usize>,
    },
    /// `stablehlo.reduce`
    Reduce {
        /// Input value.
        input: ValueId,
        /// Axes along which to reduce.
        dimensions: Vec<usize>,
        /// Combiner op.
        kind: ReduceKind,
    },
    /// `sdy.sharding_constraint`
    SdyShardingConstraint {
        /// Input value.
        input: ValueId,
        /// Constrained sharding.
        sharding: TensorSharding,
    },
    /// `sdy.reshard`
    SdyReshard {
        /// Input value.
        input: ValueId,
        /// Target sharding.
        sharding: TensorSharding,
    },
    /// `sdy.all_reduce`
    SdyAllReduce {
        /// Input value.
        input: ValueId,
        /// Mesh axes over which to all-reduce.
        axes: Vec<String>,
        /// Reduction combiner op.
        kind: ReduceKind,
    },
    /// `sdy.all_gather`
    SdyAllGather {
        /// Input value.
        input: ValueId,
        /// Tensor dimension along which to gather shards.
        gather_dim: usize,
        /// Mesh axes gathered out of `gather_dim`.
        axes: Vec<String>,
    },
    /// `sdy.reduce_scatter`
    SdyReduceScatter {
        /// Input value.
        input: ValueId,
        /// Tensor dimension along which to scatter after reduction.
        scatter_dim: usize,
        /// Mesh axes reduced and scattered across.
        axes: Vec<String>,
        /// Reduction combiner op.
        kind: ReduceKind,
    },
}

impl OpKind {
    /// Returns all operand [`ValueId`]s consumed by this op in operand order.
    #[must_use]
    pub fn operands(&self) -> Vec<ValueId> {
        match self {
            Self::Constant { .. } => Vec::new(),
            Self::Abs { input }
            | Self::Negate { input }
            | Self::Sqrt { input }
            | Self::Exponential { input }
            | Self::Log { input }
            | Self::Sine { input }
            | Self::Cosine { input }
            | Self::Tanh { input }
            | Self::Convert { input }
            | Self::BroadcastInDim { input, .. }
            | Self::Reshape { input }
            | Self::Transpose { input, .. }
            | Self::Reduce { input, .. }
            | Self::SdyShardingConstraint { input, .. }
            | Self::SdyReshard { input, .. }
            | Self::SdyAllReduce { input, .. }
            | Self::SdyAllGather { input, .. }
            | Self::SdyReduceScatter { input, .. } => vec![*input],
            Self::Add { lhs, rhs }
            | Self::Subtract { lhs, rhs }
            | Self::Multiply { lhs, rhs }
            | Self::Divide { lhs, rhs }
            | Self::Maximum { lhs, rhs }
            | Self::Minimum { lhs, rhs }
            | Self::DotGeneral { lhs, rhs, .. } => vec![*lhs, *rhs],
        }
    }

    /// Clones this op with every operand [`ValueId`] rewritten by `remap`.
    #[must_use]
    pub fn remap_operands(&self, mut remap: impl FnMut(ValueId) -> ValueId) -> Self {
        match self {
            Self::Constant { value } => Self::Constant {
                value: value.clone(),
            },
            Self::Abs { input } => Self::Abs {
                input: remap(*input),
            },
            Self::Negate { input } => Self::Negate {
                input: remap(*input),
            },
            Self::Sqrt { input } => Self::Sqrt {
                input: remap(*input),
            },
            Self::Exponential { input } => Self::Exponential {
                input: remap(*input),
            },
            Self::Log { input } => Self::Log {
                input: remap(*input),
            },
            Self::Sine { input } => Self::Sine {
                input: remap(*input),
            },
            Self::Cosine { input } => Self::Cosine {
                input: remap(*input),
            },
            Self::Tanh { input } => Self::Tanh {
                input: remap(*input),
            },
            Self::Convert { input } => Self::Convert {
                input: remap(*input),
            },
            Self::Add { lhs, rhs } => Self::Add {
                lhs: remap(*lhs),
                rhs: remap(*rhs),
            },
            Self::Subtract { lhs, rhs } => Self::Subtract {
                lhs: remap(*lhs),
                rhs: remap(*rhs),
            },
            Self::Multiply { lhs, rhs } => Self::Multiply {
                lhs: remap(*lhs),
                rhs: remap(*rhs),
            },
            Self::Divide { lhs, rhs } => Self::Divide {
                lhs: remap(*lhs),
                rhs: remap(*rhs),
            },
            Self::Maximum { lhs, rhs } => Self::Maximum {
                lhs: remap(*lhs),
                rhs: remap(*rhs),
            },
            Self::Minimum { lhs, rhs } => Self::Minimum {
                lhs: remap(*lhs),
                rhs: remap(*rhs),
            },
            Self::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => Self::BroadcastInDim {
                input: remap(*input),
                broadcast_dimensions: broadcast_dimensions.clone(),
            },
            Self::Reshape { input } => Self::Reshape {
                input: remap(*input),
            },
            Self::Transpose { input, permutation } => Self::Transpose {
                input: remap(*input),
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
                lhs: remap(*lhs),
                rhs: remap(*rhs),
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
                input: remap(*input),
                dimensions: dimensions.clone(),
                kind: *kind,
            },
            Self::SdyShardingConstraint { input, sharding } => Self::SdyShardingConstraint {
                input: remap(*input),
                sharding: sharding.clone(),
            },
            Self::SdyReshard { input, sharding } => Self::SdyReshard {
                input: remap(*input),
                sharding: sharding.clone(),
            },
            Self::SdyAllReduce { input, axes, kind } => Self::SdyAllReduce {
                input: remap(*input),
                axes: axes.clone(),
                kind: *kind,
            },
            Self::SdyAllGather {
                input,
                gather_dim,
                axes,
            } => Self::SdyAllGather {
                input: remap(*input),
                gather_dim: *gather_dim,
                axes: axes.clone(),
            },
            Self::SdyReduceScatter {
                input,
                scatter_dim,
                axes,
                kind,
            } => Self::SdyReduceScatter {
                input: remap(*input),
                scatter_dim: *scatter_dim,
                axes: axes.clone(),
                kind: *kind,
            },
        }
    }

    /// Canonical StableHLO/Shardy mnemonic string.
    #[must_use]
    pub const fn mnemonic(&self) -> &'static str {
        match self {
            Self::Constant { .. } => "stablehlo.constant",
            Self::Abs { .. } => "stablehlo.abs",
            Self::Negate { .. } => "stablehlo.negate",
            Self::Sqrt { .. } => "stablehlo.sqrt",
            Self::Exponential { .. } => "stablehlo.exponential",
            Self::Log { .. } => "stablehlo.log",
            Self::Sine { .. } => "stablehlo.sine",
            Self::Cosine { .. } => "stablehlo.cosine",
            Self::Tanh { .. } => "stablehlo.tanh",
            Self::Convert { .. } => "stablehlo.convert",
            Self::Add { .. } => "stablehlo.add",
            Self::Subtract { .. } => "stablehlo.subtract",
            Self::Multiply { .. } => "stablehlo.multiply",
            Self::Divide { .. } => "stablehlo.divide",
            Self::Maximum { .. } => "stablehlo.maximum",
            Self::Minimum { .. } => "stablehlo.minimum",
            Self::BroadcastInDim { .. } => "stablehlo.broadcast_in_dim",
            Self::Reshape { .. } => "stablehlo.reshape",
            Self::Transpose { .. } => "stablehlo.transpose",
            Self::DotGeneral { .. } => "stablehlo.dot_general",
            Self::Reduce { .. } => "stablehlo.reduce",
            Self::SdyShardingConstraint { .. } => "sdy.sharding_constraint",
            Self::SdyReshard { .. } => "sdy.reshard",
            Self::SdyAllReduce { .. } => "sdy.all_reduce",
            Self::SdyAllGather { .. } => "sdy.all_gather",
            Self::SdyReduceScatter { .. } => "sdy.reduce_scatter",
        }
    }
}

/// Typed module input parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ValueArg {
    /// Unique SSA id assigned to this input.
    pub id: ValueId,
    /// Static tensor type.
    pub ty: TensorType,
    /// Optional Shardy sharding annotation.
    pub sharding: Option<TensorSharding>,
}

/// Typed SSA operation node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Operation {
    /// Unique SSA id produced by this operation.
    pub result: ValueId,
    /// Operation payload and operands.
    pub op: OpKind,
    /// Declared static output tensor type.
    pub ty: TensorType,
    /// Optional Shardy sharding annotation on the result.
    pub sharding: Option<TensorSharding>,
}

/// Top-level StableHLO + OpenXLA Shardy IR module (`module @<name>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Module {
    /// Valid identifier for the MLIR module symbol.
    pub name: String,
    /// Declared Shardy device meshes.
    pub meshes: Vec<SdyMesh>,
    /// Function arguments of `@main`.
    pub inputs: Vec<ValueArg>,
    /// Topologically ordered SSA operations.
    pub ops: Vec<Operation>,
    /// Ordered return values of `@main`.
    pub outputs: Vec<ValueId>,
}

impl Module {
    /// Returns the highest numeric `ValueId` present in `self`, plus one.
    #[must_use]
    pub fn next_value_id(&self) -> ValueId {
        let max_in = self.inputs.iter().map(|a| a.id.0).max();
        let max_op = self.ops.iter().map(|o| o.result.0).max();
        let max_id = match (max_in, max_op) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        ValueId(max_id.map_or(0, |m| m + 1))
    }

    /// Looks up the [`TensorType`] of a defined `ValueId`.
    #[must_use]
    pub fn type_of(&self, id: ValueId) -> Option<&TensorType> {
        self.inputs
            .iter()
            .find(|a| a.id == id)
            .map(|a| &a.ty)
            .or_else(|| self.ops.iter().find(|o| o.result == id).map(|o| &o.ty))
    }

    /// Looks up the [`TensorSharding`] of a defined `ValueId`.
    #[must_use]
    pub fn sharding_of(&self, id: ValueId) -> Option<&TensorSharding> {
        self.inputs
            .iter()
            .find(|a| a.id == id)
            .and_then(|a| a.sharding.as_ref())
            .or_else(|| {
                self.ops
                    .iter()
                    .find(|o| o.result == id)
                    .and_then(|o| o.sharding.as_ref())
            })
    }
}

/// Ergonomic builder for constructing well-formed [`Module`] values with sequential SSA IDs.
#[derive(Debug, Clone)]
pub struct ModuleBuilder {
    name: String,
    meshes: Vec<SdyMesh>,
    inputs: Vec<ValueArg>,
    ops: Vec<Operation>,
    next_id: usize,
}

impl ModuleBuilder {
    /// Starts building a new module named `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            meshes: Vec::new(),
            inputs: Vec::new(),
            ops: Vec::new(),
            next_id: 0,
        }
    }

    /// Declares a [`SdyMesh`].
    pub fn add_mesh(&mut self, mesh: SdyMesh) {
        self.meshes.push(mesh);
    }

    /// Appends a function input and returns its fresh [`ValueId`].
    pub fn add_input(&mut self, ty: TensorType, sharding: Option<TensorSharding>) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        self.inputs.push(ValueArg { id, ty, sharding });
        id
    }

    /// Appends an SSA operation and returns its fresh [`ValueId`].
    pub fn add_op(
        &mut self,
        op: OpKind,
        ty: TensorType,
        sharding: Option<TensorSharding>,
    ) -> ValueId {
        let result = ValueId(self.next_id);
        self.next_id += 1;
        self.ops.push(Operation {
            result,
            op,
            ty,
            sharding,
        });
        result
    }

    /// Finalizes the [`Module`] with `outputs`.
    #[must_use]
    pub fn finish(self, outputs: Vec<ValueId>) -> Module {
        Module {
            name: self.name,
            meshes: self.meshes,
            inputs: self.inputs,
            ops: self.ops,
            outputs,
        }
    }
}

/// Losslessly widens an IEEE-754 binary16 (`u16`) bit pattern to `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Normalize binary16 subnormal into binary32 normal.
            let shift = frac.leading_zeros() - 21;
            let norm_frac = (frac << (shift + 1)) & 0x03ff;
            let norm_exp = 127 - 14 - shift;
            sign | (norm_exp << 23) | (norm_frac << 13)
        }
    } else if exp == 0x1f {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            // Preserve quiet bit and payload as quiet NaN.
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        let f32_exp = exp + (127 - 15);
        sign | (f32_exp << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Rounds an `f32` to IEEE-754 binary16 (`u16`) using round-to-nearest-even (RNE)
/// with quiet NaN and signed-zero preservation.
#[must_use]
pub fn f32_to_f16_bits_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        let payload = ((frac >> 13) as u16) & 0x03ff;
        return sign | 0x7e00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }

    if unbiased >= -14 {
        let f16_exp = ((unbiased + 15) as u16) << 10;
        let base_mant = (frac >> 13) as u16;
        let rem = frac & 0x1fff;
        let lsb = base_mant & 1;
        let round_up = rem > 0x1000 || (rem == 0x1000 && lsb == 1);
        let rounded = (f16_exp | base_mant) + u16::from(round_up);
        return sign | rounded;
    }

    // Subnormal or underflow to signed zero.
    if unbiased < -25 {
        return sign;
    }

    let full_mant = 0x0080_0000 | frac;
    let shift = (-14 - unbiased) as u32;
    // Shift by (13 + shift) bits total to align to 10-bit binary16 mantissa.
    let total_shift = 13 + shift;
    let base_mant = (full_mant >> total_shift) as u16;
    let mask = (1u32 << total_shift) - 1;
    let half = 1u32 << (total_shift - 1);
    let rem = full_mant & mask;
    let lsb = base_mant & 1;
    let round_up = rem > half || (rem == half && lsb == 1);
    sign | (base_mant + u16::from(round_up))
}
