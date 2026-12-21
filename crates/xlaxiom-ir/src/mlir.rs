// SPDX-License-Identifier: Apache-2.0

//! Canonical MLIR text printer (`emit_mlir`) and strict roundtrip parser (`parse_mlir`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use xlaxiom_core::{f32_to_bf16_bits_rne, DType, Shape};

use crate::capability::{negotiate_stablehlo_text_version, STABLEHLO_TEXT_PROFILE_VERSION};
use crate::error::IrError;
use crate::ir::{
    f32_to_f16_bits_rne, DimSharding, LiteralData, MeshAxis, Module, OpKind, Operation, ReduceKind,
    SdyMesh, TensorSharding, TensorType, ValueArg, ValueId,
};
use crate::verify::verify_module;

/// Local text subset only. Unversioned legacy modules use the same profile.
pub const STABLEHLO_VERSION: &str = STABLEHLO_TEXT_PROFILE_VERSION;

/// Maximum materialized byte length permitted for a single parsed MLIR constant literal (`64 MiB`).
pub const MAX_LITERAL_BYTES: usize = 64 * 1024 * 1024;

/// Emits canonical StableHLO + OpenXLA Shardy MLIR text for `module`.
///
/// SSA identifiers are normalized sequentially (`%arg0..` for inputs, `%v0..` for ops)
/// so that `emit_mlir(&parse_mlir(&emit_mlir(&m))?) == emit_mlir(&m)` holds even after
/// DCE/CSE rewrites that leave sparse internal [`ValueId`] numbers.
#[must_use]
pub fn emit_mlir(module: &Module) -> String {
    let mut ssa_names: BTreeMap<ValueId, String> = BTreeMap::new();
    for (idx, arg) in module.inputs.iter().enumerate() {
        ssa_names.insert(arg.id, format!("%arg{idx}"));
    }
    for (idx, op) in module.ops.iter().enumerate() {
        ssa_names.insert(op.result, format!("%v{idx}"));
    }

    let lookup_ssa = |id: ValueId| -> String {
        ssa_names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("%unknown_{}", id.0))
    };

    let mut type_map: BTreeMap<ValueId, &TensorType> = BTreeMap::new();
    for arg in &module.inputs {
        type_map.insert(arg.id, &arg.ty);
    }
    for op in &module.ops {
        type_map.insert(op.result, &op.ty);
    }
    let lookup_type = |id: ValueId| -> String {
        type_map
            .get(&id)
            .map_or_else(|| "tensor<f32>".to_string(), |ty| ty.to_string())
    };

    let mut out = String::new();
    let _ = writeln!(out, "module @{} {{", module.name);

    for mesh in &module.meshes {
        let axes_str = mesh
            .axes
            .iter()
            .map(|ax| format!("\"{}\"={}", ax.name, ax.size))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  sdy.mesh @{} = <[{}]>", mesh.name, axes_str);
    }

    let args_str = module
        .inputs
        .iter()
        .map(|arg| {
            let name = lookup_ssa(arg.id);
            match &arg.sharding {
                Some(sh) => format!("{name}: {} {{sdy.sharding = {}}}", arg.ty, fmt_sharding(sh)),
                None => format!("{name}: {}", arg.ty),
            }
        })
        .collect::<Vec<_>>()
        .join(", ");

    let ret_types: Vec<String> = module.outputs.iter().map(|&id| lookup_type(id)).collect();
    let ret_sig = if ret_types.len() == 1 {
        ret_types[0].clone()
    } else {
        format!("({})", ret_types.join(", "))
    };
    let _ = writeln!(out, "  func.func @main({args_str}) -> {ret_sig} {{");

    for op in &module.ops {
        let res = lookup_ssa(op.result);
        let sharding_attr = op.sharding.as_ref().map_or_else(String::new, |s| {
            format!(" {{sdy.sharding = {}}}", fmt_sharding(s))
        });

        match &op.op {
            OpKind::Constant { value } => {
                let dense = fmt_literal(value, op.ty.rank() == 0);
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.constant dense<{dense}>{sharding_attr} : {}",
                    op.ty
                );
            }
            OpKind::Abs { input }
            | OpKind::Negate { input }
            | OpKind::Sqrt { input }
            | OpKind::Exponential { input }
            | OpKind::Log { input }
            | OpKind::Sine { input }
            | OpKind::Cosine { input }
            | OpKind::Tanh { input } => {
                let in_ssa = lookup_ssa(*input);
                let _ = writeln!(
                    out,
                    "    {res} = {} {in_ssa}{sharding_attr} : {}",
                    op.op.mnemonic(),
                    op.ty
                );
            }
            OpKind::Convert { input } => {
                let in_ssa = lookup_ssa(*input);
                let in_ty = lookup_type(*input);
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.convert {in_ssa}{sharding_attr} : ({in_ty}) -> {}",
                    op.ty
                );
            }
            OpKind::Add { lhs, rhs }
            | OpKind::Subtract { lhs, rhs }
            | OpKind::Multiply { lhs, rhs }
            | OpKind::Divide { lhs, rhs }
            | OpKind::Maximum { lhs, rhs }
            | OpKind::Minimum { lhs, rhs } => {
                let lhs_ssa = lookup_ssa(*lhs);
                let rhs_ssa = lookup_ssa(*rhs);
                let _ = writeln!(
                    out,
                    "    {res} = {} {lhs_ssa}, {rhs_ssa}{sharding_attr} : {}",
                    op.op.mnemonic(),
                    op.ty
                );
            }
            OpKind::BroadcastInDim {
                input,
                broadcast_dimensions,
            } => {
                let in_ssa = lookup_ssa(*input);
                let in_ty = lookup_type(*input);
                let dims = fmt_usize_list(broadcast_dimensions);
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.broadcast_in_dim {in_ssa}, dims = [{dims}]{sharding_attr} : ({in_ty}) -> {}",
                    op.ty
                );
            }
            OpKind::Reshape { input } => {
                let in_ssa = lookup_ssa(*input);
                let in_ty = lookup_type(*input);
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.reshape {in_ssa}{sharding_attr} : ({in_ty}) -> {}",
                    op.ty
                );
            }
            OpKind::Transpose { input, permutation } => {
                let in_ssa = lookup_ssa(*input);
                let in_ty = lookup_type(*input);
                let dims = fmt_usize_list(permutation);
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.transpose {in_ssa}, dims = [{dims}]{sharding_attr} : ({in_ty}) -> {}",
                    op.ty
                );
            }
            OpKind::DotGeneral {
                lhs,
                rhs,
                lhs_batching_dims,
                rhs_batching_dims,
                lhs_contracting_dims,
                rhs_contracting_dims,
            } => {
                let lhs_ssa = lookup_ssa(*lhs);
                let rhs_ssa = lookup_ssa(*rhs);
                let lhs_ty = lookup_type(*lhs);
                let rhs_ty = lookup_type(*rhs);
                let lb = fmt_usize_list(lhs_batching_dims);
                let rb = fmt_usize_list(rhs_batching_dims);
                let lc = fmt_usize_list(lhs_contracting_dims);
                let rc = fmt_usize_list(rhs_contracting_dims);
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.dot_general {lhs_ssa}, {rhs_ssa}, batching_dims = [{lb}] x [{rb}], contracting_dims = [{lc}] x [{rc}]{sharding_attr} : ({lhs_ty}, {rhs_ty}) -> {}",
                    op.ty
                );
            }
            OpKind::Reduce {
                input,
                dimensions,
                kind,
            } => {
                let in_ssa = lookup_ssa(*input);
                let in_ty = lookup_type(*input);
                let dims = fmt_usize_list(dimensions);
                let scalar_ty = format!("tensor<{}>", op.ty.dtype.mlir_name());
                let _ = writeln!(
                    out,
                    "    {res} = stablehlo.reduce({in_ssa}) across dimensions = [{dims}]{sharding_attr} : ({in_ty}) -> {} reducer(%arg_a: {scalar_ty}, %arg_b: {scalar_ty}) {{",
                    op.ty
                );
                let _ = writeln!(
                    out,
                    "      %red = {} %arg_a, %arg_b : {scalar_ty}",
                    kind.mlir_op_name()
                );
                let _ = writeln!(out, "      stablehlo.return %red : {scalar_ty}");
                let _ = writeln!(out, "    }}");
            }
            OpKind::SdyShardingConstraint { input, sharding } => {
                let in_ssa = lookup_ssa(*input);
                let _ = writeln!(
                    out,
                    "    {res} = sdy.sharding_constraint {in_ssa} {} : {}",
                    fmt_sharding(sharding),
                    op.ty
                );
            }
            OpKind::SdyReshard { input, sharding } => {
                let in_ssa = lookup_ssa(*input);
                let _ = writeln!(
                    out,
                    "    {res} = sdy.reshard {in_ssa} {} : {}",
                    fmt_sharding(sharding),
                    op.ty
                );
            }
            OpKind::SdyAllReduce { input, axes, kind } => {
                let in_ssa = lookup_ssa(*input);
                let axes_str = fmt_quoted_list(axes);
                let _ = writeln!(
                    out,
                    "    {res} = sdy.all_reduce {in_ssa} axes = [{axes_str}] op = {}{sharding_attr} : {}",
                    kind.short_name(),
                    op.ty
                );
            }
            OpKind::SdyAllGather {
                input,
                gather_dim,
                axes,
            } => {
                let in_ssa = lookup_ssa(*input);
                let axes_str = fmt_quoted_list(axes);
                let _ = writeln!(
                    out,
                    "    {res} = sdy.all_gather {in_ssa} gather_dim = {gather_dim} axes = [{axes_str}]{sharding_attr} : {}",
                    op.ty
                );
            }
            OpKind::SdyReduceScatter {
                input,
                scatter_dim,
                axes,
                kind,
            } => {
                let in_ssa = lookup_ssa(*input);
                let axes_str = fmt_quoted_list(axes);
                let _ = writeln!(
                    out,
                    "    {res} = sdy.reduce_scatter {in_ssa} scatter_dim = {scatter_dim} axes = [{axes_str}] op = {}{sharding_attr} : {}",
                    kind.short_name(),
                    op.ty
                );
            }
        }
    }

    let ret_vals: Vec<String> = module.outputs.iter().map(|&id| lookup_ssa(id)).collect();
    let ret_tys_str = ret_types.join(", ");
    let _ = writeln!(out, "    return {} : {ret_tys_str}", ret_vals.join(", "));
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");

    out
}

fn fmt_usize_list(vals: &[usize]) -> String {
    vals.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_quoted_list(vals: &[String]) -> String {
    vals.iter()
        .map(|v| format!("\"{v}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_sharding(s: &TensorSharding) -> String {
    let dims = s
        .dim_shardings
        .iter()
        .map(|dim| {
            let mut parts: Vec<String> = dim.axes.iter().map(|ax| format!("\"{ax}\"")).collect();
            if !dim.is_closed {
                parts.push("?".to_string());
            }
            format!("{{{}}}", parts.join(", "))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut extra = String::new();
    if !s.replicated_axes.is_empty() {
        let _ = write!(
            extra,
            ", replicated={{{}}}",
            fmt_quoted_list(&s.replicated_axes)
        );
    }
    if !s.unreduced_axes.is_empty() {
        let _ = write!(
            extra,
            ", unreduced={{{}}}",
            fmt_quoted_list(&s.unreduced_axes)
        );
    }
    format!("#sdy.sharding<@{}, [{dims}]{extra}>", s.mesh_name)
}

fn fmt_literal(data: &LiteralData, is_scalar: bool) -> String {
    let items: Vec<String> = match data {
        LiteralData::F16(v) | LiteralData::BF16(v) => {
            v.iter().map(|b| format!("0x{b:04x}")).collect()
        }
        LiteralData::F32(v) => v.iter().map(|b| format!("0x{b:08x}")).collect(),
        LiteralData::F64(v) => v.iter().map(|b| format!("0x{b:016x}")).collect(),
        LiteralData::I32(v) => v.iter().map(ToString::to_string).collect(),
        LiteralData::I64(v) => v.iter().map(ToString::to_string).collect(),
        LiteralData::Bool(v) => v
            .iter()
            .map(|&b| if b == 0 { "false" } else { "true" }.to_string())
            .collect(),
    };
    if is_scalar && items.len() == 1 {
        items[0].clone()
    } else {
        format!("[{}]", items.join(", "))
    }
}

/// Strictly parses canonical StableHLO + OpenXLA Shardy MLIR text into a verified [`Module`].
pub fn parse_mlir(text: &str) -> Result<Module, IrError> {
    let mut parser = Parser::new(text);
    let module = parser.parse_module()?;
    verify_module(&module)?;
    Ok(module)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn err(&self, message: impl Into<String>) -> IrError {
        IrError::MlirParseError {
            line: self.line,
            message: message.into(),
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'\n' {
                    self.line += 1;
                    self.pos += 1;
                } else if b.is_ascii_whitespace() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.src[self.pos..].starts_with("//") {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn starts_with(&mut self, prefix: &str) -> bool {
        self.skip_ws_and_comments();
        self.src[self.pos..].starts_with(prefix)
    }

    fn expect(&mut self, expected: &str) -> Result<(), IrError> {
        self.skip_ws_and_comments();
        if self.src[self.pos..].starts_with(expected) {
            for &b in expected.as_bytes() {
                if b == b'\n' {
                    self.line += 1;
                }
            }
            self.pos += expected.len();
            Ok(())
        } else {
            let preview: String = self.src[self.pos..].chars().take(24).collect();
            Err(self.err(format!("expected {expected:?}, found {preview:?}")))
        }
    }

    fn consume_if(&mut self, prefix: &str) -> bool {
        self.skip_ws_and_comments();
        if self.src[self.pos..].starts_with(prefix) {
            self.pos += prefix.len();
            true
        } else {
            false
        }
    }

    fn parse_symbol(&mut self) -> Result<String, IrError> {
        self.expect("@")?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected symbol identifier after '@'"));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_ssa_name(&mut self) -> Result<String, IrError> {
        self.expect("%")?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected SSA name after '%'"));
        }
        Ok(format!("%{}", &self.src[start..self.pos]))
    }

    fn parse_quoted_string(&mut self) -> Result<String, IrError> {
        self.expect("\"")?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = self.src[start..self.pos].to_string();
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' || b == b'\n' || b == b'\r' {
                return Err(self.err("invalid escape or newline in quoted identifier"));
            }
            self.pos += 1;
        }
        Err(self.err("unterminated quoted string"))
    }

    fn parse_usize(&mut self) -> Result<usize, IrError> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err("expected unsigned integer"));
        }
        self.src[start..self.pos]
            .parse::<usize>()
            .map_err(|_| self.err("usize overflow"))
    }

    fn parse_mnemonic(&mut self) -> Result<String, IrError> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected operation mnemonic"));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_tensor_type(&mut self) -> Result<TensorType, IrError> {
        self.expect("tensor<")?;
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'>' {
            if self.bytes[self.pos] == b'\n' {
                return Err(self.err("unexpected newline inside tensor<...>"));
            }
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return Err(self.err("unterminated tensor<...>"));
        }
        let body = self.src[start..self.pos].trim();
        self.pos += 1; // '>'
        if body.is_empty() {
            return Err(self.err("empty tensor<> type"));
        }
        let parts: Vec<&str> = body.split('x').collect();
        let dtype_str = *parts
            .last()
            .ok_or_else(|| self.err("missing tensor dtype"))?;
        let dtype = DType::from_mlir_name(dtype_str)
            .map_err(|_| self.err(format!("unknown tensor dtype {dtype_str:?}")))?;
        let mut dims = Vec::with_capacity(parts.len().saturating_sub(1));
        for dim_part in &parts[..parts.len() - 1] {
            let dim = dim_part
                .parse::<usize>()
                .map_err(|_| self.err(format!("invalid tensor dimension {dim_part:?}")))?;
            dims.push(dim);
        }
        Ok(TensorType::new(Shape::new(dims)?, dtype))
    }

    fn parse_usize_list(&mut self) -> Result<Vec<usize>, IrError> {
        self.expect("[")?;
        let mut items = Vec::new();
        if self.consume_if("]") {
            return Ok(items);
        }
        loop {
            items.push(self.parse_usize()?);
            if self.consume_if("]") {
                return Ok(items);
            }
            self.expect(",")?;
        }
    }

    fn parse_quoted_list(&mut self) -> Result<Vec<String>, IrError> {
        self.expect("[")?;
        let mut items = Vec::new();
        if self.consume_if("]") {
            return Ok(items);
        }
        loop {
            items.push(self.parse_quoted_string()?);
            if self.consume_if("]") {
                return Ok(items);
            }
            self.expect(",")?;
        }
    }

    fn parse_axis_brace_set(&mut self) -> Result<Vec<String>, IrError> {
        self.expect("{")?;
        let mut items = Vec::new();
        if self.consume_if("}") {
            return Ok(items);
        }
        loop {
            items.push(self.parse_quoted_string()?);
            if self.consume_if("}") {
                return Ok(items);
            }
            self.expect(",")?;
        }
    }

    fn parse_dim_sharding(&mut self) -> Result<DimSharding, IrError> {
        self.expect("{")?;
        let mut axes = Vec::new();
        let mut is_closed = true;
        if self.consume_if("}") {
            return Ok(DimSharding { axes, is_closed });
        }
        loop {
            if self.consume_if("?") {
                is_closed = false;
                if self.consume_if("}") {
                    return Ok(DimSharding { axes, is_closed });
                }
                return Err(self.err("'?' must be the final item in a dim sharding"));
            }
            axes.push(self.parse_quoted_string()?);
            if self.consume_if("}") {
                return Ok(DimSharding { axes, is_closed });
            }
            self.expect(",")?;
        }
    }

    fn parse_sharding_attr(&mut self) -> Result<TensorSharding, IrError> {
        self.expect("#sdy.sharding<")?;
        let mesh_name = self.parse_symbol()?;
        self.expect(",")?;
        self.expect("[")?;
        let mut dim_shardings = Vec::new();
        if !self.consume_if("]") {
            loop {
                dim_shardings.push(self.parse_dim_sharding()?);
                if self.consume_if("]") {
                    break;
                }
                self.expect(",")?;
            }
        }
        let mut replicated_axes = None;
        let mut unreduced_axes = None;
        while self.consume_if(",") {
            if self.consume_if("replicated") {
                if replicated_axes.is_some() {
                    return Err(self.err("duplicate replicated clause in #sdy.sharding<...>"));
                }
                self.expect("=")?;
                replicated_axes = Some(self.parse_axis_brace_set()?);
            } else if self.consume_if("unreduced") {
                if unreduced_axes.is_some() {
                    return Err(self.err("duplicate unreduced clause in #sdy.sharding<...>"));
                }
                self.expect("=")?;
                unreduced_axes = Some(self.parse_axis_brace_set()?);
            } else {
                return Err(self.err("unexpected field in #sdy.sharding<...>"));
            }
        }
        self.expect(">")?;
        Ok(TensorSharding {
            mesh_name,
            dim_shardings,
            replicated_axes: replicated_axes.unwrap_or_default(),
            unreduced_axes: unreduced_axes.unwrap_or_default(),
        })
    }

    fn parse_optional_sharding_dict(&mut self) -> Result<Option<TensorSharding>, IrError> {
        if !self.consume_if("{") {
            return Ok(None);
        }
        self.expect("sdy.sharding")?;
        self.expect("=")?;
        let sh = self.parse_sharding_attr()?;
        self.expect("}")?;
        Ok(Some(sh))
    }

    fn parse_mesh(&mut self) -> Result<SdyMesh, IrError> {
        self.expect("sdy.mesh")?;
        let name = self.parse_symbol()?;
        self.expect("=")?;
        self.expect("<")?;
        self.expect("[")?;
        let mut axes = Vec::new();
        if !self.consume_if("]") {
            loop {
                let ax_name = self.parse_quoted_string()?;
                self.expect("=")?;
                let size = self.parse_usize()?;
                axes.push(MeshAxis::new(ax_name, size));
                if self.consume_if("]") {
                    break;
                }
                self.expect(",")?;
            }
        }
        self.expect(">")?;
        Ok(SdyMesh::new(name, axes))
    }

    fn parse_dense_tokens(&mut self) -> Result<(Vec<String>, bool), IrError> {
        self.expect("dense<")?;
        self.skip_ws_and_comments();
        let is_array = self.consume_if("[");
        if !is_array {
            let tok = self.read_scalar_token()?;
            self.expect(">")?;
            return Ok((vec![tok], true));
        }
        let mut tokens = Vec::new();
        if self.consume_if("]") {
            self.expect(">")?;
            return Ok((tokens, false));
        }
        loop {
            tokens.push(self.read_scalar_token()?);
            if self.consume_if("]") {
                self.expect(">")?;
                return Ok((tokens, false));
            }
            self.expect(",")?;
        }
    }

    fn read_scalar_token(&mut self) -> Result<String, IrError> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected scalar constant token"));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_literal_data(
        &self,
        tokens: &[String],
        is_splat: bool,
        ty: &TensorType,
    ) -> Result<LiteralData, IrError> {
        let count = ty.shape.checked_num_elements()?;
        let byte_len = ty.shape.checked_byte_len(ty.dtype)?;
        if byte_len > MAX_LITERAL_BYTES || byte_len > isize::MAX as usize {
            return Err(self.err(format!(
                "constant literal size {byte_len} bytes exceeds maximum limit of {MAX_LITERAL_BYTES} bytes"
            )));
        }

        let is_single_splat = is_splat && tokens.len() == 1;
        if !is_single_splat && tokens.len() != count {
            return Err(IrError::LiteralCountMismatch {
                expected: count,
                actual: tokens.len(),
            });
        }

        match ty.dtype {
            DType::F16 => {
                if is_single_splat {
                    return Ok(LiteralData::F16(vec![
                        self.parse_f16_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_f16_token(tok)?);
                }
                Ok(LiteralData::F16(out))
            }
            DType::BF16 => {
                if is_single_splat {
                    return Ok(LiteralData::BF16(vec![
                        self.parse_bf16_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_bf16_token(tok)?);
                }
                Ok(LiteralData::BF16(out))
            }
            DType::F32 => {
                if is_single_splat {
                    return Ok(LiteralData::F32(vec![
                        self.parse_f32_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_f32_token(tok)?);
                }
                Ok(LiteralData::F32(out))
            }
            DType::F64 => {
                if is_single_splat {
                    return Ok(LiteralData::F64(vec![
                        self.parse_f64_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_f64_token(tok)?);
                }
                Ok(LiteralData::F64(out))
            }
            DType::I32 => {
                if is_single_splat {
                    return Ok(LiteralData::I32(vec![
                        self.parse_i32_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_i32_token(tok)?);
                }
                Ok(LiteralData::I32(out))
            }
            DType::I64 => {
                if is_single_splat {
                    return Ok(LiteralData::I64(vec![
                        self.parse_i64_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_i64_token(tok)?);
                }
                Ok(LiteralData::I64(out))
            }
            DType::Bool => {
                if is_single_splat {
                    return Ok(LiteralData::Bool(vec![
                        self.parse_bool_token(&tokens[0])?;
                        count
                    ]));
                }
                let mut out = Vec::with_capacity(count);
                for tok in tokens {
                    out.push(self.parse_bool_token(tok)?);
                }
                Ok(LiteralData::Bool(out))
            }
        }
    }

    fn parse_f16_token(&self, tok: &str) -> Result<u16, IrError> {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if hex.len() != 4 {
                return Err(self.err(format!("expected 4-digit hex literal for f16, got {tok:?}")));
            }
            u16::from_str_radix(hex, 16)
                .map_err(|_| self.err(format!("invalid hex literal {tok:?}")))
        } else {
            let v = tok
                .parse::<f32>()
                .map_err(|_| self.err(format!("invalid f16 literal {tok:?}")))?;
            Ok(f32_to_f16_bits_rne(v))
        }
    }

    fn parse_bf16_token(&self, tok: &str) -> Result<u16, IrError> {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if hex.len() != 4 {
                return Err(self.err(format!(
                    "expected 4-digit hex literal for bf16, got {tok:?}"
                )));
            }
            u16::from_str_radix(hex, 16)
                .map_err(|_| self.err(format!("invalid hex literal {tok:?}")))
        } else {
            let v = tok
                .parse::<f32>()
                .map_err(|_| self.err(format!("invalid bf16 literal {tok:?}")))?;
            Ok(f32_to_bf16_bits_rne(v))
        }
    }

    fn parse_f32_token(&self, tok: &str) -> Result<u32, IrError> {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if hex.len() != 8 {
                return Err(self.err(format!("expected 8-digit hex literal for f32, got {tok:?}")));
            }
            u32::from_str_radix(hex, 16)
                .map_err(|_| self.err(format!("invalid hex literal {tok:?}")))
        } else {
            let v = tok
                .parse::<f32>()
                .map_err(|_| self.err(format!("invalid f32 literal {tok:?}")))?;
            Ok(v.to_bits())
        }
    }

    fn parse_f64_token(&self, tok: &str) -> Result<u64, IrError> {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if hex.len() != 16 {
                return Err(self.err(format!(
                    "expected 16-digit hex literal for f64, got {tok:?}"
                )));
            }
            u64::from_str_radix(hex, 16)
                .map_err(|_| self.err(format!("invalid hex literal {tok:?}")))
        } else {
            let v = tok
                .parse::<f64>()
                .map_err(|_| self.err(format!("invalid f64 literal {tok:?}")))?;
            Ok(v.to_bits())
        }
    }

    fn parse_i32_token(&self, tok: &str) -> Result<i32, IrError> {
        tok.parse::<i32>()
            .map_err(|_| self.err(format!("invalid i32 literal {tok:?}")))
    }

    fn parse_i64_token(&self, tok: &str) -> Result<i64, IrError> {
        tok.parse::<i64>()
            .map_err(|_| self.err(format!("invalid i64 literal {tok:?}")))
    }

    fn parse_bool_token(&self, tok: &str) -> Result<u8, IrError> {
        match tok {
            "true" | "1" => Ok(1),
            "false" | "0" => Ok(0),
            _ => Err(self.err(format!("invalid bool literal {tok:?}"))),
        }
    }

    fn parse_module(&mut self) -> Result<Module, IrError> {
        self.expect("module")?;
        let mod_name = self.parse_symbol()?;
        // Check transport metadata before lowering to canonical (unversioned) IR.
        if self.consume_if("attributes") {
            self.expect("{")?;
            self.expect("xlaxiom.stablehlo_version")?;
            self.expect("=")?;
            let version = self.parse_quoted_string()?;
            self.expect("}")?;
            negotiate_stablehlo_text_version(Some(&version))?;
        }
        self.expect("{")?;

        let mut meshes = Vec::new();
        while self.starts_with("sdy.mesh") {
            meshes.push(self.parse_mesh()?);
        }

        self.expect("func.func")?;
        let func_name = self.parse_symbol()?;
        if func_name != "main" {
            return Err(self.err(format!("expected @main function, got @{func_name}")));
        }

        self.expect("(")?;
        let mut ssa_map: BTreeMap<String, ValueId> = BTreeMap::new();
        let mut type_map: BTreeMap<ValueId, TensorType> = BTreeMap::new();
        let mut seen_ssa: BTreeSet<String> = BTreeSet::new();
        let mut next_id = 0usize;
        let mut inputs = Vec::new();

        if !self.consume_if(")") {
            loop {
                let ssa = self.parse_ssa_name()?;
                if !seen_ssa.insert(ssa.clone()) {
                    return Err(self.err(format!("duplicate function argument SSA {ssa}")));
                }
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                let sharding = self.parse_optional_sharding_dict()?;
                let id = ValueId(next_id);
                next_id += 1;
                ssa_map.insert(ssa, id);
                type_map.insert(id, ty.clone());
                inputs.push(ValueArg { id, ty, sharding });
                if self.consume_if(")") {
                    break;
                }
                self.expect(",")?;
            }
        }

        self.expect("->")?;
        let mut sig_ret_types = Vec::new();
        if self.consume_if("(") {
            if !self.consume_if(")") {
                loop {
                    sig_ret_types.push(self.parse_tensor_type()?);
                    if self.consume_if(")") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
        } else {
            sig_ret_types.push(self.parse_tensor_type()?);
        }
        self.expect("{")?;

        let mut ops = Vec::new();
        while !self.starts_with("return") {
            let res_ssa = self.parse_ssa_name()?;
            if !seen_ssa.insert(res_ssa.clone()) {
                return Err(self.err(format!("duplicate SSA definition {res_ssa}")));
            }
            self.expect("=")?;
            let op_name = self.parse_mnemonic()?;
            let parsed_op = self.parse_operation(&op_name, &ssa_map, &type_map)?;
            let id = ValueId(next_id);
            next_id += 1;
            ssa_map.insert(res_ssa, id);
            type_map.insert(id, parsed_op.1.clone());
            ops.push(Operation {
                result: id,
                op: parsed_op.0,
                ty: parsed_op.1,
                sharding: parsed_op.2,
            });
        }

        self.expect("return")?;
        let mut outputs = Vec::new();
        loop {
            let ret_ssa = self.parse_ssa_name()?;
            let id = *ssa_map
                .get(&ret_ssa)
                .ok_or_else(|| self.err(format!("undefined return SSA {ret_ssa}")))?;
            outputs.push(id);
            if !self.consume_if(",") {
                break;
            }
        }
        self.expect(":")?;
        let mut ret_types = Vec::new();
        loop {
            ret_types.push(self.parse_tensor_type()?);
            if !self.consume_if(",") {
                break;
            }
        }
        if ret_types != sig_ret_types {
            return Err(self.err(format!(
                "return types {ret_types:?} do not match signature return types {sig_ret_types:?}"
            )));
        }
        if outputs.len() != ret_types.len() {
            return Err(self.err("return value count does not match return type count"));
        }
        for (&out_id, expected_ty) in outputs.iter().zip(&ret_types) {
            let actual_ty = inputs
                .iter()
                .find(|a| a.id == out_id)
                .map(|a| &a.ty)
                .or_else(|| ops.iter().find(|o| o.result == out_id).map(|o| &o.ty))
                .ok_or(IrError::UndefinedValueId(out_id))?;
            if actual_ty != expected_ty {
                return Err(IrError::TypeMismatch {
                    context: "func.return",
                    expected: expected_ty.to_string(),
                    actual: actual_ty.to_string(),
                });
            }
        }

        self.expect("}")?;
        self.expect("}")?;
        self.skip_ws_and_comments();
        if self.pos < self.bytes.len() {
            let trailing: String = self.src[self.pos..].chars().take(24).collect();
            return Err(self.err(format!("unexpected trailing tokens: {trailing:?}")));
        }

        Ok(Module {
            name: mod_name,
            meshes,
            inputs,
            ops,
            outputs,
        })
    }

    fn lookup_operand(&mut self, ssa_map: &BTreeMap<String, ValueId>) -> Result<ValueId, IrError> {
        let ssa = self.parse_ssa_name()?;
        ssa_map
            .get(&ssa)
            .copied()
            .ok_or_else(|| self.err(format!("undefined or non-dominated SSA operand {ssa}")))
    }

    fn parse_operation(
        &mut self,
        op_name: &str,
        ssa_map: &BTreeMap<String, ValueId>,
        type_map: &BTreeMap<ValueId, TensorType>,
    ) -> Result<(OpKind, TensorType, Option<TensorSharding>), IrError> {
        let check_in_ty = |id: ValueId, parsed: &TensorType| -> Result<(), IrError> {
            let actual = &type_map[&id];
            if actual != parsed {
                return Err(IrError::TypeMismatch {
                    context: "MLIR operand signature",
                    expected: actual.to_string(),
                    actual: parsed.to_string(),
                });
            }
            Ok(())
        };
        match op_name {
            "stablehlo.constant" => {
                let (tokens, is_splat) = self.parse_dense_tokens()?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                let value = self.parse_literal_data(&tokens, is_splat, &ty)?;
                Ok((OpKind::Constant { value }, ty, sharding))
            }
            "stablehlo.abs"
            | "stablehlo.negate"
            | "stablehlo.sqrt"
            | "stablehlo.exponential"
            | "stablehlo.log"
            | "stablehlo.sine"
            | "stablehlo.cosine"
            | "stablehlo.tanh" => {
                let input = self.lookup_operand(ssa_map)?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                let op = match op_name {
                    "stablehlo.abs" => OpKind::Abs { input },
                    "stablehlo.negate" => OpKind::Negate { input },
                    "stablehlo.sqrt" => OpKind::Sqrt { input },
                    "stablehlo.exponential" => OpKind::Exponential { input },
                    "stablehlo.log" => OpKind::Log { input },
                    "stablehlo.sine" => OpKind::Sine { input },
                    "stablehlo.cosine" => OpKind::Cosine { input },
                    "stablehlo.tanh" => OpKind::Tanh { input },
                    _ => unreachable!(),
                };
                Ok((op, ty, sharding))
            }
            "stablehlo.convert" => {
                let input = self.lookup_operand(ssa_map)?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                self.expect("(")?;
                let in_ty = self.parse_tensor_type()?;
                check_in_ty(input, &in_ty)?;
                self.expect(")")?;
                self.expect("->")?;
                let ty = self.parse_tensor_type()?;
                Ok((OpKind::Convert { input }, ty, sharding))
            }
            "stablehlo.add" | "stablehlo.subtract" | "stablehlo.multiply" | "stablehlo.divide"
            | "stablehlo.maximum" | "stablehlo.minimum" => {
                let lhs = self.lookup_operand(ssa_map)?;
                self.expect(",")?;
                let rhs = self.lookup_operand(ssa_map)?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                let op = match op_name {
                    "stablehlo.add" => OpKind::Add { lhs, rhs },
                    "stablehlo.subtract" => OpKind::Subtract { lhs, rhs },
                    "stablehlo.multiply" => OpKind::Multiply { lhs, rhs },
                    "stablehlo.divide" => OpKind::Divide { lhs, rhs },
                    "stablehlo.maximum" => OpKind::Maximum { lhs, rhs },
                    "stablehlo.minimum" => OpKind::Minimum { lhs, rhs },
                    _ => unreachable!(),
                };
                Ok((op, ty, sharding))
            }
            "stablehlo.broadcast_in_dim" => {
                let input = self.lookup_operand(ssa_map)?;
                self.expect(",")?;
                self.expect("dims")?;
                self.expect("=")?;
                let broadcast_dimensions = self.parse_usize_list()?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                self.expect("(")?;
                let in_ty = self.parse_tensor_type()?;
                check_in_ty(input, &in_ty)?;
                self.expect(")")?;
                self.expect("->")?;
                let ty = self.parse_tensor_type()?;
                Ok((
                    OpKind::BroadcastInDim {
                        input,
                        broadcast_dimensions,
                    },
                    ty,
                    sharding,
                ))
            }
            "stablehlo.reshape" => {
                let input = self.lookup_operand(ssa_map)?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                self.expect("(")?;
                let in_ty = self.parse_tensor_type()?;
                check_in_ty(input, &in_ty)?;
                self.expect(")")?;
                self.expect("->")?;
                let ty = self.parse_tensor_type()?;
                Ok((OpKind::Reshape { input }, ty, sharding))
            }
            "stablehlo.transpose" => {
                let input = self.lookup_operand(ssa_map)?;
                self.expect(",")?;
                self.expect("dims")?;
                self.expect("=")?;
                let permutation = self.parse_usize_list()?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                self.expect("(")?;
                let in_ty = self.parse_tensor_type()?;
                check_in_ty(input, &in_ty)?;
                self.expect(")")?;
                self.expect("->")?;
                let ty = self.parse_tensor_type()?;
                Ok((OpKind::Transpose { input, permutation }, ty, sharding))
            }
            "stablehlo.dot_general" => {
                let lhs = self.lookup_operand(ssa_map)?;
                self.expect(",")?;
                let rhs = self.lookup_operand(ssa_map)?;
                self.expect(",")?;
                let (lhs_batching_dims, rhs_batching_dims) = if self.consume_if("batching_dims") {
                    self.expect("=")?;
                    let lb = self.parse_usize_list()?;
                    self.expect("x")?;
                    let rb = self.parse_usize_list()?;
                    self.expect(",")?;
                    (lb, rb)
                } else {
                    (Vec::new(), Vec::new())
                };
                self.expect("contracting_dims")?;
                self.expect("=")?;
                let lhs_contracting_dims = self.parse_usize_list()?;
                self.expect("x")?;
                let rhs_contracting_dims = self.parse_usize_list()?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                self.expect("(")?;
                let lhs_ty = self.parse_tensor_type()?;
                check_in_ty(lhs, &lhs_ty)?;
                self.expect(",")?;
                let rhs_ty = self.parse_tensor_type()?;
                check_in_ty(rhs, &rhs_ty)?;
                self.expect(")")?;
                self.expect("->")?;
                let ty = self.parse_tensor_type()?;
                Ok((
                    OpKind::DotGeneral {
                        lhs,
                        rhs,
                        lhs_batching_dims,
                        rhs_batching_dims,
                        lhs_contracting_dims,
                        rhs_contracting_dims,
                    },
                    ty,
                    sharding,
                ))
            }
            "stablehlo.reduce" => {
                self.expect("(")?;
                let input = self.lookup_operand(ssa_map)?;
                self.expect(")")?;
                self.expect("across")?;
                self.expect("dimensions")?;
                self.expect("=")?;
                let dimensions = self.parse_usize_list()?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                self.expect("(")?;
                let in_ty = self.parse_tensor_type()?;
                check_in_ty(input, &in_ty)?;
                self.expect(")")?;
                self.expect("->")?;
                let ty = self.parse_tensor_type()?;
                let expected_scalar = TensorType::scalar(ty.dtype);
                self.expect("reducer")?;
                self.expect("(")?;
                let arg_a = self.parse_ssa_name()?;
                self.expect(":")?;
                let a_ty = self.parse_tensor_type()?;
                if a_ty != expected_scalar {
                    return Err(self.err("reducer arg_a type must match scalar element type"));
                }
                self.expect(",")?;
                let arg_b = self.parse_ssa_name()?;
                self.expect(":")?;
                let b_ty = self.parse_tensor_type()?;
                if b_ty != expected_scalar {
                    return Err(self.err("reducer arg_b type must match scalar element type"));
                }
                self.expect(")")?;
                self.expect("{")?;
                let red_res = self.parse_ssa_name()?;
                if arg_a == arg_b || red_res == arg_a || red_res == arg_b {
                    return Err(self.err("duplicate SSA definition in reducer"));
                }
                self.expect("=")?;
                let red_op = self.parse_mnemonic()?;
                let kind = match red_op.as_str() {
                    "stablehlo.add" => ReduceKind::Add,
                    "stablehlo.multiply" => ReduceKind::Multiply,
                    "stablehlo.maximum" => ReduceKind::Maximum,
                    "stablehlo.minimum" => ReduceKind::Minimum,
                    _ => return Err(self.err(format!("unsupported reducer op {red_op:?}"))),
                };
                let ra = self.parse_ssa_name()?;
                self.expect(",")?;
                let rb = self.parse_ssa_name()?;
                if ra != arg_a || rb != arg_b {
                    return Err(self.err("reducer body must apply combiner to reducer args"));
                }
                self.expect(":")?;
                let r_ty = self.parse_tensor_type()?;
                if r_ty != expected_scalar {
                    return Err(self.err("reducer op type must match scalar element type"));
                }
                self.expect("stablehlo.return")?;
                let ret_red = self.parse_ssa_name()?;
                if ret_red != red_res {
                    return Err(self.err("stablehlo.return must return reducer result"));
                }
                self.expect(":")?;
                let ret_ty = self.parse_tensor_type()?;
                if ret_ty != expected_scalar {
                    return Err(self.err("reducer return type must match scalar element type"));
                }
                self.expect("}")?;
                Ok((
                    OpKind::Reduce {
                        input,
                        dimensions,
                        kind,
                    },
                    ty,
                    sharding,
                ))
            }
            "sdy.sharding_constraint" => {
                let input = self.lookup_operand(ssa_map)?;
                let sharding = self.parse_sharding_attr()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                Ok((
                    OpKind::SdyShardingConstraint {
                        input,
                        sharding: sharding.clone(),
                    },
                    ty,
                    Some(sharding),
                ))
            }
            "sdy.reshard" => {
                let input = self.lookup_operand(ssa_map)?;
                let sharding = self.parse_sharding_attr()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                Ok((
                    OpKind::SdyReshard {
                        input,
                        sharding: sharding.clone(),
                    },
                    ty,
                    Some(sharding),
                ))
            }
            "sdy.all_reduce" => {
                let input = self.lookup_operand(ssa_map)?;
                self.expect("axes")?;
                self.expect("=")?;
                let axes = self.parse_quoted_list()?;
                self.expect("op")?;
                self.expect("=")?;
                let kind_name = self.parse_mnemonic()?;
                let kind = ReduceKind::from_short_name(&kind_name)
                    .ok_or_else(|| self.err(format!("unknown reduce op {kind_name:?}")))?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                Ok((OpKind::SdyAllReduce { input, axes, kind }, ty, sharding))
            }
            "sdy.all_gather" => {
                let input = self.lookup_operand(ssa_map)?;
                self.expect("gather_dim")?;
                self.expect("=")?;
                let gather_dim = self.parse_usize()?;
                self.expect("axes")?;
                self.expect("=")?;
                let axes = self.parse_quoted_list()?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                Ok((
                    OpKind::SdyAllGather {
                        input,
                        gather_dim,
                        axes,
                    },
                    ty,
                    sharding,
                ))
            }
            "sdy.reduce_scatter" => {
                let input = self.lookup_operand(ssa_map)?;
                self.expect("scatter_dim")?;
                self.expect("=")?;
                let scatter_dim = self.parse_usize()?;
                self.expect("axes")?;
                self.expect("=")?;
                let axes = self.parse_quoted_list()?;
                self.expect("op")?;
                self.expect("=")?;
                let kind_name = self.parse_mnemonic()?;
                let kind = ReduceKind::from_short_name(&kind_name)
                    .ok_or_else(|| self.err(format!("unknown reduce op {kind_name:?}")))?;
                let sharding = self.parse_optional_sharding_dict()?;
                self.expect(":")?;
                let ty = self.parse_tensor_type()?;
                Ok((
                    OpKind::SdyReduceScatter {
                        input,
                        scatter_dim,
                        axes,
                        kind,
                    },
                    ty,
                    sharding,
                ))
            }
            _ => Err(self.err(format!("unknown MLIR operation {op_name:?}"))),
        }
    }
}
