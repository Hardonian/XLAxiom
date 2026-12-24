# SPDX-License-Identifier: Apache-2.0
"""Python <-> Rust compiler interop and content-addressed incremental receipt cache."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .model import Workload, infer_dtype, infer_shape
from .pjrt_bridge import compile_mlir_in_process
from .pjrt_bridge import max_ulp_f32 as bridge_max_ulp_f32
from .pjrt_bridge import sram_execute_unary_f32 as bridge_sram_execute_unary_f32
from .receipts import (
    U64_MAX,
    CompilationReceipt,
    JsonValue,
    PassRecord,
    PrecisionContract,
    ReceiptVerificationError,
    parse_canonical_json,
    to_canonical_json,
    verify_receipt_json,
)
from .stablehlo import _DTYPE_TO_MLIR, _mlir_type, export_stablehlo
from .storage import atomic_write_text

COMPILE_SCHEMA_VERSION = "xlaxiom.compile.v1"
# Local text subset. This is not a VHLO portable artifact version.
STABLEHLO_VERSION = "1.0.0"


def _check_version(version: object) -> None:
    if version != STABLEHLO_VERSION:
        raise ReceiptVerificationError(
            "unsupported_stablehlo_version",
            f"Expected StableHLO text profile {STABLEHLO_VERSION}, received {version!r}",
        )


_BINARY_OP_MAP: dict[str, str] = {
    "add": "stablehlo.add",
    "sub": "stablehlo.subtract",
    "mul": "stablehlo.multiply",
    "div": "stablehlo.divide",
    "maximum": "stablehlo.maximum",
    "minimum": "stablehlo.minimum",
}

_UNARY_OP_MAP: dict[str, str] = {
    "abs": "stablehlo.abs",
    "neg": "stablehlo.negate",
    "sqrt": "stablehlo.sqrt",
    "exp": "stablehlo.exponential",
    "log": "stablehlo.log",
    "sin": "stablehlo.sine",
    "cos": "stablehlo.cosine",
    "tanh": "stablehlo.tanh",
}

_REDUCER_OP_MAP: dict[str, str] = {
    "sum": "stablehlo.add",
    "mean": "stablehlo.add",
    "prod": "stablehlo.multiply",
    "max": "stablehlo.maximum",
    "min": "stablehlo.minimum",
}


def _validate_lower_hex32(value: object, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ReceiptVerificationError(
            "invalid_hex_length",
            f"{field}: expected 64-character lowercase hex digest",
        )
    if re.fullmatch(r"[0-9a-f]+", value):
        return value
    for idx, ch in enumerate(value):
        if not ("0" <= ch <= "9" or "a" <= ch <= "f"):
            raise ReceiptVerificationError(
                "invalid_hex_digit",
                f"{field}: invalid lowercase hex char {ch!r} at index {idx}",
            )
    return value


def _require_u64(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > U64_MAX:
        raise ReceiptVerificationError(
            "json_type_mismatch",
            f"{field}: expected unsigned 64-bit integer",
        )
    return value


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ReceiptVerificationError("json_type_mismatch", f"{field}: expected string")
    return value


def _prod(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


@dataclass(frozen=True)
class ModuleCostReport:
    """Static compute FLOPs, peak live memory, and Shardy ICI communication cost report."""

    op_count: int
    total_flops: int
    peak_live_bytes: int
    collective_ici_bytes: int
    reshard_count: int
    all_reduce_count: int
    all_gather_count: int
    reduce_scatter_count: int

    def to_json_value(self) -> dict[str, JsonValue]:
        return {
            "all_gather_count": self.all_gather_count,
            "all_reduce_count": self.all_reduce_count,
            "collective_ici_bytes": self.collective_ici_bytes,
            "op_count": self.op_count,
            "peak_live_bytes": self.peak_live_bytes,
            "reduce_scatter_count": self.reduce_scatter_count,
            "reshard_count": self.reshard_count,
            "total_flops": self.total_flops,
        }

    @classmethod
    def from_json_value(cls, value: object, context: str = "ModuleCostReport") -> ModuleCostReport:
        if not isinstance(value, dict):
            raise ReceiptVerificationError("json_type_mismatch", f"{context}: expected JSON object")
        mapping = dict(value)
        required_fields = (
            "all_gather_count",
            "all_reduce_count",
            "collective_ici_bytes",
            "op_count",
            "peak_live_bytes",
            "reduce_scatter_count",
            "reshard_count",
            "total_flops",
        )
        parsed: dict[str, int] = {}
        for key in required_fields:
            if key not in mapping:
                raise ReceiptVerificationError(
                    "missing_json_field",
                    f"missing required JSON field {key!r} in {context}",
                )
            parsed[key] = _require_u64(mapping.pop(key), f"{context}.{key}")
        if mapping:
            extra = next(iter(mapping))
            raise ReceiptVerificationError(
                "unknown_json_field",
                f"unknown JSON field {extra!r} in {context}",
            )
        return cls(
            op_count=parsed["op_count"],
            total_flops=parsed["total_flops"],
            peak_live_bytes=parsed["peak_live_bytes"],
            collective_ici_bytes=parsed["collective_ici_bytes"],
            reshard_count=parsed["reshard_count"],
            all_reduce_count=parsed["all_reduce_count"],
            all_gather_count=parsed["all_gather_count"],
            reduce_scatter_count=parsed["reduce_scatter_count"],
        )


@dataclass(frozen=True)
class CompiledWorkloadArtifact:
    """Result of compiling a `Workload` with proof-carrying receipt and static cost metrics."""

    workload_sha256: str
    cache_key: str
    source_mlir: str
    optimized_mlir: str
    cost_before: ModuleCostReport
    cost_after: ModuleCostReport
    receipt: CompilationReceipt
    cache_hit: bool
    engine: str


def default_precision_contract(workload: Workload, *, max_ulp: int = 0) -> PrecisionContract:
    """Construct the canonical `PrecisionContract` matching Rust `xlaxiom-compile`."""
    workload.validate()
    shapes: dict[str, tuple[int, ...]] = {inp.name: inp.shape for inp in workload.inputs}
    np_dtypes: dict[str, np.dtype[np.generic]] = {
        inp.name: np.dtype(inp.dtype) for inp in workload.inputs
    }
    for node in workload.nodes:
        shapes[node.output] = infer_shape(node, shapes)
        np_dtypes[node.output] = infer_dtype(node, np_dtypes)

    first_out_dtype = np_dtypes[workload.outputs[0]].name
    mlir_dtype = _DTYPE_TO_MLIR.get(first_out_dtype, first_out_dtype)
    contract = PrecisionContract(
        dtype=mlir_dtype,
        max_ulp=max_ulp,
        preserve_signed_zero=True,
        preserve_nan=True,
        preserve_subnormals=True,
        allow_fast_math=False,
    )
    contract.validate()
    return contract


def compute_cache_key(canonical_source_mlir: str, contract: PrecisionContract) -> str:
    """Compute content-addressed cache key `SHA256(canonical_source_mlir + '\\n' + contract)`."""
    payload = f"{canonical_source_mlir}\n{contract.to_canonical_json()}".encode()
    return hashlib.sha256(payload).hexdigest()


def _emit_canonical_mlir_and_cost(workload: Workload) -> tuple[str, ModuleCostReport, bool]:
    """Emit canonical MLIR matching `xlaxiom_ir::emit_mlir` and compute Python cost metrics.

    Returns `(canonical_mlir, cost_report, needs_canonical_input)` where `needs_canonical_input`
    indicates whether raw `export_stablehlo(workload)` differs in syntax unsupported by the strict
    MLIR parser (multi-output return parens, implicit broadcast, or `%argN` SSA name collision).
    """
    workload.validate()
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    np_dtypes: dict[str, np.dtype[np.generic]] = {}
    ssa_map: dict[str, str] = {}
    value_bytes: dict[str, int] = {}

    for idx, inp in enumerate(workload.inputs):
        shapes[inp.name] = inp.shape
        dtypes[inp.name] = inp.dtype
        np_dt = np.dtype(inp.dtype)
        np_dtypes[inp.name] = np_dt
        ssa = f"%arg{idx}"
        ssa_map[inp.name] = ssa
        value_bytes[ssa] = _prod(inp.shape) * np_dt.itemsize

    for node in workload.nodes:
        sh = infer_shape(node, shapes)
        dt = infer_dtype(node, np_dtypes)
        shapes[node.output] = sh
        dtypes[node.output] = dt.name
        np_dtypes[node.output] = dt

    arg_ssa_names = {f"arg{idx}" for idx in range(len(workload.inputs))}
    needs_canonical_input = len(workload.outputs) > 1

    func_args = [
        f"%arg{idx}: {_mlir_type(inp.shape, inp.dtype)}" for idx, inp in enumerate(workload.inputs)
    ]
    out_types = [_mlir_type(shapes[o], dtypes[o]) for o in workload.outputs]
    ret_sig = f"({', '.join(out_types)})" if len(out_types) > 1 else out_types[0]

    lines: list[str] = [
        "module @xlaxiom {",
        f"  func.func @main({', '.join(func_args)}) -> {ret_sig} {{",
    ]

    # Sequential emitted ops tracked as (out_ssa, operands, out_bytes, op_flops)
    emitted_ops: list[tuple[str, tuple[str, ...], int, int]] = []
    next_op_idx = 0

    def alloc_ssa() -> str:
        nonlocal next_op_idx
        name = f"%v{next_op_idx}"
        next_op_idx += 1
        return name

    for node in workload.nodes:
        if node.output in arg_ssa_names:
            needs_canonical_input = True

        out_name = node.output
        out_shape = shapes[out_name]
        out_dtype = dtypes[out_name]
        out_type = _mlir_type(out_shape, out_dtype)
        out_elems = _prod(out_shape)
        out_bytes = out_elems * np_dtypes[out_name].itemsize

        if node.op in _BINARY_OP_MAP:
            lhs_name, rhs_name = node.inputs
            lhs_ssa = ssa_map[lhs_name]
            rhs_ssa = ssa_map[rhs_name]

            if shapes[lhs_name] != out_shape:
                needs_canonical_input = True
                lhs_in_shape = shapes[lhs_name]
                b_dims = [len(out_shape) - len(lhs_in_shape) + i for i in range(len(lhs_in_shape))]
                b_ssa = alloc_ssa()
                lhs_in_type = _mlir_type(lhs_in_shape, dtypes[lhs_name])
                b_type = _mlir_type(out_shape, dtypes[lhs_name])
                b_bytes = out_elems * np_dtypes[lhs_name].itemsize
                dims_s = ", ".join(str(d) for d in b_dims)
                lines.append(
                    f"    {b_ssa} = stablehlo.broadcast_in_dim {lhs_ssa}, dims = [{dims_s}] : "
                    f"({lhs_in_type}) -> {b_type}"
                )
                value_bytes[b_ssa] = b_bytes
                emitted_ops.append((b_ssa, (lhs_ssa,), b_bytes, 0))
                lhs_ssa = b_ssa

            if shapes[rhs_name] != out_shape:
                needs_canonical_input = True
                rhs_in_shape = shapes[rhs_name]
                b_dims = [len(out_shape) - len(rhs_in_shape) + i for i in range(len(rhs_in_shape))]
                b_ssa = alloc_ssa()
                rhs_in_type = _mlir_type(rhs_in_shape, dtypes[rhs_name])
                b_type = _mlir_type(out_shape, dtypes[rhs_name])
                b_bytes = out_elems * np_dtypes[rhs_name].itemsize
                dims_s = ", ".join(str(d) for d in b_dims)
                lines.append(
                    f"    {b_ssa} = stablehlo.broadcast_in_dim {rhs_ssa}, dims = [{dims_s}] : "
                    f"({rhs_in_type}) -> {b_type}"
                )
                value_bytes[b_ssa] = b_bytes
                emitted_ops.append((b_ssa, (rhs_ssa,), b_bytes, 0))
                rhs_ssa = b_ssa

            out_ssa = alloc_ssa()
            ssa_map[out_name] = out_ssa
            value_bytes[out_ssa] = out_bytes
            lines.append(
                f"    {out_ssa} = {_BINARY_OP_MAP[node.op]} {lhs_ssa}, {rhs_ssa} : {out_type}"
            )
            emitted_ops.append((out_ssa, (lhs_ssa, rhs_ssa), out_bytes, out_elems))

        elif node.op in _UNARY_OP_MAP:
            in_ssa = ssa_map[node.inputs[0]]
            out_ssa = alloc_ssa()
            ssa_map[out_name] = out_ssa
            value_bytes[out_ssa] = out_bytes
            lines.append(f"    {out_ssa} = {_UNARY_OP_MAP[node.op]} {in_ssa} : {out_type}")
            emitted_ops.append((out_ssa, (in_ssa,), out_bytes, out_elems))

        elif node.op == "square":
            in_ssa = ssa_map[node.inputs[0]]
            out_ssa = alloc_ssa()
            ssa_map[out_name] = out_ssa
            value_bytes[out_ssa] = out_bytes
            lines.append(f"    {out_ssa} = stablehlo.multiply {in_ssa}, {in_ssa} : {out_type}")
            emitted_ops.append((out_ssa, (in_ssa, in_ssa), out_bytes, out_elems))

        elif node.op == "reshape":
            in_ssa = ssa_map[node.inputs[0]]
            in_type = _mlir_type(shapes[node.inputs[0]], dtypes[node.inputs[0]])
            out_ssa = alloc_ssa()
            ssa_map[out_name] = out_ssa
            value_bytes[out_ssa] = out_bytes
            lines.append(f"    {out_ssa} = stablehlo.reshape {in_ssa} : ({in_type}) -> {out_type}")
            emitted_ops.append((out_ssa, (in_ssa,), out_bytes, 0))

        elif node.op == "transpose":
            in_name = node.inputs[0]
            in_ssa = ssa_map[in_name]
            in_shape = shapes[in_name]
            in_type = _mlir_type(in_shape, dtypes[in_name])
            raw_axes = node.params.get("axes")
            axes = (
                tuple(reversed(range(len(in_shape))))
                if raw_axes is None
                else tuple(int(a) for a in raw_axes)
            )
            dims_str = ", ".join(str(a) for a in axes)
            out_ssa = alloc_ssa()
            ssa_map[out_name] = out_ssa
            value_bytes[out_ssa] = out_bytes
            lines.append(
                f"    {out_ssa} = stablehlo.transpose {in_ssa}, dims = [{dims_str}] : "
                f"({in_type}) -> {out_type}"
            )
            emitted_ops.append((out_ssa, (in_ssa,), out_bytes, 0))

        elif node.op == "matmul":
            lhs_name, rhs_name = node.inputs
            lhs_ssa = ssa_map[lhs_name]
            rhs_ssa = ssa_map[rhs_name]
            in0_type = _mlir_type(shapes[lhs_name], dtypes[lhs_name])
            in1_type = _mlir_type(shapes[rhs_name], dtypes[rhs_name])
            contracting = shapes[lhs_name][1]
            out_ssa = alloc_ssa()
            ssa_map[out_name] = out_ssa
            value_bytes[out_ssa] = out_bytes
            lines.append(
                f"    {out_ssa} = stablehlo.dot_general {lhs_ssa}, {rhs_ssa}, "
                f"batching_dims = [] x [], contracting_dims = [1] x [0] : "
                f"({in0_type}, {in1_type}) -> {out_type}"
            )
            emitted_ops.append(
                (out_ssa, (lhs_ssa, rhs_ssa), out_bytes, 2 * out_elems * contracting)
            )

        elif node.op in _REDUCER_OP_MAP:
            in_name = node.inputs[0]
            in_ssa = ssa_map[in_name]
            in_shape = shapes[in_name]
            in_type = _mlir_type(in_shape, dtypes[in_name])
            in_elems = _prod(in_shape)
            rank = len(in_shape)
            raw_axis = node.params.get("axis")
            if raw_axis is None:
                norm_axes = tuple(range(rank))
            elif isinstance(raw_axis, int):
                norm_axes = (raw_axis + rank if raw_axis < 0 else raw_axis,)
            else:
                norm_axes = tuple(int(a) + rank if int(a) < 0 else int(a) for a in raw_axis)
            axis_str = ", ".join(str(a) for a in norm_axes)
            elem_dt = _DTYPE_TO_MLIR.get(out_dtype, out_dtype)
            reducer_op = _REDUCER_OP_MAP[node.op]
            keepdims = bool(node.params.get("keepdims", False))
            reduced_shape = tuple(d for idx, d in enumerate(in_shape) if idx not in norm_axes)
            reduced_type = _mlir_type(reduced_shape, out_dtype)
            reduced_bytes = _prod(reduced_shape) * np_dtypes[out_name].itemsize

            reduce_ssa = alloc_ssa()
            value_bytes[reduce_ssa] = reduced_bytes
            lines.append(
                f"    {reduce_ssa} = stablehlo.reduce({in_ssa}) across dimensions = [{axis_str}] : "
                f"({in_type}) -> {reduced_type} "
                f"reducer(%arg_a: tensor<{elem_dt}>, %arg_b: tensor<{elem_dt}>) {{"
            )
            lines.append(f"      %red = {reducer_op} %arg_a, %arg_b : tensor<{elem_dt}>")
            lines.append(f"      stablehlo.return %red : tensor<{elem_dt}>")
            lines.append("    }")
            emitted_ops.append((reduce_ssa, (in_ssa,), reduced_bytes, in_elems))

            if keepdims:
                out_ssa = alloc_ssa()
                ssa_map[out_name] = out_ssa
                value_bytes[out_ssa] = out_bytes
                lines.append(
                    f"    {out_ssa} = stablehlo.reshape {reduce_ssa} : "
                    f"({reduced_type}) -> {out_type}"
                )
                emitted_ops.append((out_ssa, (reduce_ssa,), out_bytes, 0))
            else:
                ssa_map[out_name] = reduce_ssa

        else:
            raise ValueError(f"unsupported operation {node.op!r} for canonical StableHLO emission")

    ret_ssas = [ssa_map[o] for o in workload.outputs]
    lines.append(f"    return {', '.join(ret_ssas)} : {', '.join(out_types)}")
    lines.append("  }")
    lines.append("}")
    lines.append("")
    canonical_mlir = "\n".join(lines)

    # Topological liveness scan matching xlaxiom_ir::cost::estimate_module_cost
    last_use: dict[str, int] = {}
    for op_idx, (_, operands, _, _) in enumerate(emitted_ops):
        for operand in operands:
            last_use[operand] = op_idx
    for ret_ssa in ret_ssas:
        last_use[ret_ssa] = len(emitted_ops) + 1

    live: set[str] = {f"%arg{idx}" for idx in range(len(workload.inputs))}
    live_bytes = sum(value_bytes[ssa] for ssa in live)
    peak_live_bytes = live_bytes

    for ssa in list(live):
        if ssa not in last_use:
            live.remove(ssa)
            live_bytes -= value_bytes[ssa]

    total_flops = 0
    for op_idx, (out_ssa, operands, out_bytes, op_flops) in enumerate(emitted_ops):
        total_flops += op_flops
        if out_ssa not in live:
            live.add(out_ssa)
            live_bytes += out_bytes
        if live_bytes > peak_live_bytes:
            peak_live_bytes = live_bytes
        for operand in operands:
            if last_use.get(operand, -1) <= op_idx and operand in live:
                live.remove(operand)
                live_bytes -= value_bytes[operand]
        if out_ssa not in last_use and out_ssa in live:
            live.remove(out_ssa)
            live_bytes -= value_bytes[out_ssa]

    report = ModuleCostReport(
        op_count=len(emitted_ops),
        total_flops=total_flops,
        peak_live_bytes=peak_live_bytes,
        collective_ici_bytes=0,
        reshard_count=0,
        all_reduce_count=0,
        all_gather_count=0,
        reduce_scatter_count=0,
    )
    return canonical_mlir, report, needs_canonical_input


def _verify_cache_artifact(
    artifact: CompiledWorkloadArtifact,
    hmac_key: bytes | None,
    expected_source: str | None = None,
    require_hmac: bool = False,
) -> None:
    receipt = artifact.receipt
    if hmac_key == b"":
        raise ReceiptVerificationError("empty_hmac_key", "Supply a nonempty HMAC key")
    try:
        source = hashlib.sha256(artifact.source_mlir.encode()).hexdigest()
        target = hashlib.sha256(artifact.optimized_mlir.encode()).hexdigest()
    except UnicodeEncodeError as exc:
        raise ReceiptVerificationError("invalid_utf8", "Cache MLIR must be UTF-8 text") from exc
    if source != receipt.source_ir_sha256:
        raise ReceiptVerificationError(
            "source_hash_mismatch",
            "Cached source MLIR differs from the receipt. Rebuild the entry.",
        )
    receipt.verify(
        expected_source_ir_sha256=expected_source,
        expected_target_ir_sha256=target,
        expected_mesh_commitment_sha256=hashlib.sha256(b"").hexdigest(),
        hmac_key=hmac_key,
        require_hmac=require_hmac or receipt.hmac_sha256_tag is not None,
    )
    if compute_cache_key(artifact.source_mlir, receipt.precision_contract) != artifact.cache_key:
        raise ReceiptVerificationError("cache_key_mismatch", "Source or precision policy changed")
    fallback = any(p.pass_name == "python-fallback-identity" for p in receipt.passes)
    valid_engines = (
        {"python-fallback"} if fallback else {"xlaxiom-compile-rust", "xlaxiom-capi-rust"}
    )
    if artifact.engine not in valid_engines:
        raise ReceiptVerificationError("engine_mismatch", "Compiler does not match receipt passes")


class IncrementalReceiptCache:
    """Content-addressed, fail-closed receipt and compiled-MLIR cache."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, cache_key: str) -> Path:
        validated = _validate_lower_hex32(cache_key, "cache_key")
        return self.cache_dir / f"{validated}.json"

    def get(
        self,
        cache_key: str,
        expected_source_ir_sha256: str | None = None,
        hmac_key: bytes | None = None,
        require_hmac: bool | None = None,
    ) -> CompiledWorkloadArtifact | None:
        """Load and strictly verify a cached artifact; fail closed on any tampering."""
        path = self._entry_path(cache_key)
        if hmac_key == b"":
            raise ReceiptVerificationError("empty_hmac_key", "Supply a nonempty HMAC key")
        if require_hmac and hmac_key is None:
            raise ReceiptVerificationError(
                "missing_hmac_key", "Supply a key for authenticated reads"
            )
        try:
            raw_bytes = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ReceiptVerificationError(
                "corrupt_cache_entry",
                f"failed to read cached receipt artifact {path}: {exc}",
            ) from exc

        parsed = parse_canonical_json(raw_bytes)
        if not isinstance(parsed, dict):
            raise ReceiptVerificationError(
                "corrupt_cache_entry",
                "cached receipt artifact must be a JSON object",
            )
        mapping = dict(parsed)
        required = (
            "cache_key",
            "cost_after",
            "cost_before",
            "engine",
            "optimized_mlir",
            "receipt",
            "source_mlir",
            "workload_sha256",
        )
        for field in required:
            if field not in mapping:
                raise ReceiptVerificationError(
                    "missing_json_field",
                    f"missing required JSON field {field!r} in cached artifact",
                )

        # Legacy entries still have to prove their canonical source bytes.
        _check_version(mapping.pop("stablehlo_version", STABLEHLO_VERSION))
        stored_key = _require_str(mapping.pop("cache_key"), "cache.cache_key")
        if stored_key != cache_key:
            raise ReceiptVerificationError(
                "cache_key_mismatch",
                f"cached entry cache_key {stored_key!r} does not match requested {cache_key!r}",
            )

        cost_before = ModuleCostReport.from_json_value(
            mapping.pop("cost_before"), context="cache.cost_before"
        )
        cost_after = ModuleCostReport.from_json_value(
            mapping.pop("cost_after"), context="cache.cost_after"
        )
        engine = _require_str(mapping.pop("engine"), "cache.engine")
        optimized_mlir = _require_str(mapping.pop("optimized_mlir"), "cache.optimized_mlir")
        source_mlir = _require_str(mapping.pop("source_mlir"), "cache.source_mlir")
        workload_sha256 = _validate_lower_hex32(
            mapping.pop("workload_sha256"), "cache.workload_sha256"
        )
        receipt_val = mapping.pop("receipt")
        if mapping:
            extra = next(iter(mapping))
            raise ReceiptVerificationError(
                "unknown_json_field",
                f"unknown JSON field {extra!r} in cached artifact",
            )

        # The enclosing canonical parser already validated the nested JSON.
        receipt = CompilationReceipt.from_json_value(receipt_val)
        artifact = CompiledWorkloadArtifact(
            workload_sha256=workload_sha256,
            cache_key=cache_key,
            source_mlir=source_mlir,
            optimized_mlir=optimized_mlir,
            cost_before=cost_before,
            cost_after=cost_after,
            receipt=receipt,
            cache_hit=True,
            engine=engine,
        )

        _verify_cache_artifact(artifact, hmac_key, expected_source_ir_sha256, bool(require_hmac))
        if artifact.engine == "python-fallback":
            logging.getLogger(__name__).warning(
                "cached_python_fallback: using a verified Python identity receipt"
            )
        return artifact

    def put(self, artifact: CompiledWorkloadArtifact, *, hmac_key: bytes | None = None) -> Path:
        """Atomically persist a verified `CompiledWorkloadArtifact` to the cache."""
        validated_key = _validate_lower_hex32(artifact.cache_key, "artifact.cache_key")
        _verify_cache_artifact(artifact, hmac_key)
        ModuleCostReport.from_json_value(artifact.cost_before.to_json_value())
        ModuleCostReport.from_json_value(artifact.cost_after.to_json_value())
        payload: dict[str, JsonValue] = {
            "stablehlo_version": STABLEHLO_VERSION,
            "cache_key": validated_key,
            "cost_after": artifact.cost_after.to_json_value(),
            "cost_before": artifact.cost_before.to_json_value(),
            "engine": artifact.engine,
            "optimized_mlir": artifact.optimized_mlir,
            "receipt": artifact.receipt.to_json_value(),
            "source_mlir": artifact.source_mlir,
            "workload_sha256": _validate_lower_hex32(
                artifact.workload_sha256, "artifact.workload_sha256"
            ),
        }
        try:
            return atomic_write_text(self._entry_path(validated_key), to_canonical_json(payload))
        except OSError as exc:
            raise ReceiptVerificationError(
                "cache_write_failed", f"Cannot save cache entry in {self.cache_dir}: {exc}"
            ) from exc


def find_xlaxiom_compile_binary() -> Path | None:
    """Locate the `xlaxiom-compile` binary via env var, PATH, or Cargo target dirs."""
    env_override = os.environ.get("XLAXIOM_COMPILE_BIN", "").strip()
    if env_override:
        candidate = Path(env_override)
        if candidate.is_file():
            return candidate
        raise ReceiptVerificationError(
            "compiler_unavailable", "XLAXIOM_COMPILE_BIN does not point to a compiler file"
        )

    which_path = shutil.which("xlaxiom-compile")
    if which_path:
        candidate = Path(which_path)
        if candidate.is_file():
            return candidate

    repo_root = Path(__file__).resolve().parents[2]
    roots = [repo_root]
    cwd = Path.cwd()
    if cwd != repo_root:
        roots.append(cwd)

    exe_names = (
        ("xlaxiom-compile.exe", "xlaxiom-compile") if os.name == "nt" else ("xlaxiom-compile",)
    )
    for root in roots:
        for profile in ("release", "debug"):
            for exe_name in exe_names:
                candidate = root / "target" / profile / exe_name
                if candidate.is_file():
                    return candidate
    return None


def _parse_and_verify_compile_payload(
    stdout_text: str,
    *,
    workload_sha256: str,
    cache_key: str,
    canonical_mlir: str,
    expected_source_ir_sha256: str,
    expected_mesh_sha256: str,
    hmac_key: bytes | None,
    engine: str,
) -> CompiledWorkloadArtifact:
    parsed = parse_canonical_json(stdout_text.strip())
    if not isinstance(parsed, dict):
        raise ReceiptVerificationError(
            "json_type_mismatch", "xlaxiom-compile output must be a JSON object"
        )
    mapping = dict(parsed)
    schema_version = _require_str(mapping.get("schema_version"), "compile_output.schema_version")
    if schema_version != COMPILE_SCHEMA_VERSION:
        raise ReceiptVerificationError(
            "schema_version_mismatch",
            f"expected {COMPILE_SCHEMA_VERSION!r}, got {schema_version!r}",
        )

    optimized_mlir = _require_str(mapping.get("optimized_mlir"), "compile_output.optimized_mlir")
    cost_before = ModuleCostReport.from_json_value(
        mapping.get("cost_before"), context="compile_output.cost_before"
    )
    cost_after = ModuleCostReport.from_json_value(
        mapping.get("cost_after"), context="compile_output.cost_after"
    )
    if "stablehlo_version" in mapping:
        _check_version(mapping["stablehlo_version"])
    receipt_val = mapping.get("receipt")
    expected_target_ir_sha256 = hashlib.sha256(optimized_mlir.encode("utf-8")).hexdigest()
    receipt = verify_receipt_json(
        to_canonical_json(receipt_val),
        strict_canonical=True,
        expected_source_ir_sha256=expected_source_ir_sha256,
        expected_target_ir_sha256=expected_target_ir_sha256,
        expected_mesh_commitment_sha256=expected_mesh_sha256,
        hmac_key=hmac_key,
        require_hmac=(hmac_key is not None),
    )
    return CompiledWorkloadArtifact(
        workload_sha256=workload_sha256,
        cache_key=cache_key,
        source_mlir=canonical_mlir,
        optimized_mlir=optimized_mlir,
        cost_before=cost_before,
        cost_after=cost_after,
        receipt=receipt,
        cache_hit=False,
        engine=engine,
    )


def fast_max_ulp_f32(
    actual: object,
    desired: object,
    *,
    allow_python_fallback: bool = True,
) -> float:
    """In-process C-ABI fast path for exact `float32` max ULP error with NumPy fallback."""
    return bridge_max_ulp_f32(actual, desired, allow_python_fallback=allow_python_fallback)


def fast_sram_unary_f32(
    op_name: str,
    values: object,
    *,
    sram_bytes: int | None = None,
    allow_python_fallback: bool = True,
) -> tuple[np.ndarray[Any, Any], int]:
    """In-process C-ABI SRAM unary `float32` fast path with NumPy fallback."""
    return bridge_sram_execute_unary_f32(
        op_name,
        values,
        sram_bytes=sram_bytes,
        allow_python_fallback=allow_python_fallback,
    )


def compile_workload_with_receipt(
    workload: Workload,
    *,
    cache_dir: str | Path | None = None,
    hmac_key: bytes | None = None,
    allow_python_fallback: bool = True,
    stablehlo_version: str = STABLEHLO_VERSION,
    prefer_in_process: bool = False,
) -> CompiledWorkloadArtifact:
    """Compile `workload` via Rust `xlaxiom-capi` / `xlaxiom-compile` (or fallback) with receipt."""
    _check_version(stablehlo_version)
    workload.validate()
    if hmac_key is not None and len(hmac_key) == 0:
        raise ReceiptVerificationError("empty_hmac_key", "hmac_key must not be empty when provided")

    workload_sha256 = workload.digest()
    source_mlir = export_stablehlo(workload)
    canonical_mlir, py_cost, needs_canonical_input = _emit_canonical_mlir_and_cost(workload)
    expected_source_ir_sha256 = hashlib.sha256(canonical_mlir.encode("utf-8")).hexdigest()
    expected_mesh_sha256 = hashlib.sha256(b"").hexdigest()
    contract = default_precision_contract(workload, max_ulp=0)
    cache_key = compute_cache_key(canonical_mlir, contract)

    cache = IncrementalReceiptCache(cache_dir) if cache_dir is not None else None
    if cache is not None:
        cached = cache.get(
            cache_key,
            expected_source_ir_sha256=expected_source_ir_sha256,
            hmac_key=hmac_key,
        )
        if cached is not None:
            # Different workload labels and seeds may share the same canonical IR.
            return replace(cached, workload_sha256=workload_sha256)

    mlir_input = canonical_mlir if needs_canonical_input else source_mlir
    mlir_input = mlir_input.replace(
        "module @xlaxiom {",
        f'module @xlaxiom attributes {{xlaxiom.stablehlo_version = "{stablehlo_version}"}} {{',
        1,
    )

    capi_json: str | None = None
    if prefer_in_process or os.environ.get("XLAXIOM_USE_CAPI", "").strip() == "1":
        try:
            capi_json = compile_mlir_in_process(mlir_input, hmac_key=hmac_key, enable_egraph=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ReceiptVerificationError(
                "compiler_rejected_mlir",
                f"xlaxiom-capi in-process compilation failed: {exc}",
            ) from exc

    if capi_json is not None:
        artifact = _parse_and_verify_compile_payload(
            capi_json,
            workload_sha256=workload_sha256,
            cache_key=cache_key,
            canonical_mlir=canonical_mlir,
            expected_source_ir_sha256=expected_source_ir_sha256,
            expected_mesh_sha256=expected_mesh_sha256,
            hmac_key=hmac_key,
            engine="xlaxiom-capi-rust",
        )
    else:
        binary = find_xlaxiom_compile_binary()
        if binary is not None:
            cmd = [str(binary), "--mlir", "-"]
            mlir_bytes = mlir_input.encode("utf-8")
            if hmac_key is not None:
                cmd.append("--hmac-key-stdin")
                stdin_payload = struct.pack(">I", len(hmac_key)) + hmac_key + mlir_bytes
            else:
                stdin_payload = mlir_bytes
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_payload,
                    capture_output=True,
                    check=False,
                )
                stdout_text = proc.stdout.decode("utf-8")
                stderr_text = proc.stderr.decode("utf-8", errors="replace")
            except (OSError, UnicodeError) as exc:
                raise ReceiptVerificationError(
                    "compiler_io_error", "Cannot run the compiler or decode its output"
                ) from exc
            if proc.returncode != 0:
                detail = stderr_text.strip()
                raise ReceiptVerificationError(
                    "compiler_rejected_mlir",
                    f"xlaxiom-compile failed with exit code {proc.returncode}: {detail}",
                )

            artifact = _parse_and_verify_compile_payload(
                stdout_text,
                workload_sha256=workload_sha256,
                cache_key=cache_key,
                canonical_mlir=canonical_mlir,
                expected_source_ir_sha256=expected_source_ir_sha256,
                expected_mesh_sha256=expected_mesh_sha256,
                hmac_key=hmac_key,
                engine="xlaxiom-compile-rust",
            )
        else:
            if not allow_python_fallback:
                raise FileNotFoundError(
                    "xlaxiom-compile binary not found and allow_python_fallback=False"
                )
            logging.getLogger(__name__).warning(
                "python_fallback: Rust compiler unavailable, using Python identity compilation"
            )
            receipt = CompilationReceipt.build(
                source_ir_sha256=expected_source_ir_sha256,
                mesh_commitment_sha256=expected_mesh_sha256,
                precision_contract=contract,
                pass_records=[
                    PassRecord(
                        pass_name="python-fallback-identity",
                        output_ir_sha256=expected_source_ir_sha256,
                        observed_max_ulp=0,
                        signed_zero_preserved=True,
                        nan_preserved=True,
                        subnormals_preserved=True,
                    )
                ],
                hmac_key=hmac_key,
            )
            receipt = verify_receipt_json(
                receipt.to_canonical_json(),
                strict_canonical=True,
                expected_source_ir_sha256=expected_source_ir_sha256,
                expected_target_ir_sha256=expected_source_ir_sha256,
                expected_mesh_commitment_sha256=expected_mesh_sha256,
                hmac_key=hmac_key,
                require_hmac=(hmac_key is not None),
            )
            artifact = CompiledWorkloadArtifact(
                workload_sha256=workload_sha256,
                cache_key=cache_key,
                source_mlir=canonical_mlir,
                optimized_mlir=canonical_mlir,
                cost_before=py_cost,
                cost_after=py_cost,
                receipt=receipt,
                cache_hit=False,
                engine="python-fallback",
            )

    if cache is not None:
        cache.put(artifact, hmac_key=hmac_key)

    return artifact
