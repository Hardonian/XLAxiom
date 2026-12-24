# SPDX-License-Identifier: Apache-2.0
"""Sound FP8 (`E4M3`/`E5M2`), FP16, and subnormal latency-trap symbolic abstract interpreter.

Computes outward-rounded scalar interval enclosures across declarative :class:`Workload`
DAGs so every concrete evaluation within the input bounds is soundly contained (`0` false
negatives). Reports typed overflow, subnormal-flush, NaN-propagation, and division-by-zero
hazards for FP8 E4M3 (`max = 448.0`, `min_normal = 2^-6`), FP8 E5M2 (`max = 57344.0`,
`min_normal = 2^-14`), and FP16 (`max = 65504.0`, `min_normal = 2^-14`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import Workload, infer_dtype, infer_shape

PRECISION_AUDIT_SCHEMA_VERSION = "xlaxiom.precision-audit.v1"

FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORMAL = 2.0**-6  # 0.015625
FP8_E5M2_MAX = 57344.0
FP8_E5M2_MIN_NORMAL = 2.0**-14
FP16_MAX = 65504.0
FP16_MIN_NORMAL = 2.0**-14

FORMAT_SPECS: dict[str, tuple[float, float]] = {
    "fp8_e4m3": (FP8_E4M3_MAX, FP8_E4M3_MIN_NORMAL),
    "fp8_e5m2": (FP8_E5M2_MAX, FP8_E5M2_MIN_NORMAL),
    "fp16": (FP16_MAX, FP16_MIN_NORMAL),
}

_F64_MAX = float(np.finfo(np.float64).max)
_F32_MAX = float(np.finfo(np.float32).max)


def _next_up(x: float) -> float:
    if math.isnan(x) or x == math.inf:
        return x
    return float(math.nextafter(x, math.inf))


def _next_down(x: float) -> float:
    if math.isnan(x) or x == -math.inf:
        return x
    return float(math.nextafter(x, -math.inf))


@dataclass(frozen=True)
class ScalarInterval:
    """Sound scalar interval enclosure over extended IEEE-754 floating-point values."""

    min: float
    max: float
    may_be_nan: bool = False
    may_be_inf: bool = False
    may_flush_subnormal: bool = False
    may_be_pos_inf: bool = False
    may_be_neg_inf: bool = False

    @classmethod
    def finite(cls, lo: float, hi: float) -> ScalarInterval:
        if math.isnan(lo) or math.isnan(hi):
            return cls.top()
        a, b = (lo, hi) if lo <= hi else (hi, lo)
        neg_inf = a == -math.inf
        pos_inf = b == math.inf
        min_v = a if math.isfinite(a) else -_F64_MAX
        max_v = b if math.isfinite(b) else _F64_MAX
        draft = cls(
            min=min_v,
            max=max_v,
            may_be_nan=False,
            may_be_inf=neg_inf or pos_inf,
            may_flush_subnormal=False,
            may_be_pos_inf=pos_inf,
            may_be_neg_inf=neg_inf,
        )
        return cls(
            min=draft.min,
            max=draft.max,
            may_be_nan=draft.may_be_nan,
            may_be_inf=draft.may_be_inf,
            may_flush_subnormal=draft.may_be_subnormal_in("fp8_e4m3"),
            may_be_pos_inf=draft.may_be_pos_inf,
            may_be_neg_inf=draft.may_be_neg_inf,
        )

    @classmethod
    def top(cls) -> ScalarInterval:
        return cls(
            min=-_F64_MAX,
            max=_F64_MAX,
            may_be_nan=True,
            may_be_inf=True,
            may_flush_subnormal=True,
            may_be_pos_inf=True,
            may_be_neg_inf=True,
        )

    def has_finite(self) -> bool:
        return math.isfinite(self.min) and math.isfinite(self.max) and self.min <= self.max

    def contains_zero(self) -> bool:
        return self.has_finite() and self.min <= 0.0 <= self.max

    def contains_value(self, value: float) -> bool:
        if math.isnan(value):
            return self.may_be_nan
        if math.isinf(value):
            return (
                (self.may_be_pos_inf or self.may_be_inf)
                if value > 0
                else (self.may_be_neg_inf or self.may_be_inf)
            )
        return self.has_finite() and self.min <= value <= self.max

    def may_be_subnormal_in(self, fmt: str) -> bool:
        if not self.has_finite():
            return False
        _, min_normal = FORMAT_SPECS[fmt]
        if self.min == 0.0 and self.max == 0.0:
            return False
        if self.min <= 0.0 <= self.max:
            return True
        min_abs = min(abs(self.min), abs(self.max))
        return 0.0 < min_abs < min_normal

    def may_overflow_in(self, fmt: str) -> bool:
        if self.may_be_inf or self.may_be_pos_inf or self.may_be_neg_inf:
            return True
        if not self.has_finite():
            return False
        max_finite, _ = FORMAT_SPECS[fmt]
        return abs(self.min) > max_finite or abs(self.max) > max_finite

    def to_dict(self) -> dict[str, Any]:
        return {
            "min": str(self.min),
            "max": str(self.max),
            "may_be_nan": self.may_be_nan,
            "may_be_inf": self.may_be_inf,
            "may_flush_subnormal": self.may_flush_subnormal,
        }


def _finalize(
    lo: float,
    hi: float,
    may_be_nan: bool,
    may_be_pos_inf: bool,
    may_be_neg_inf: bool,
) -> ScalarInterval:
    if math.isnan(lo) or math.isnan(hi):
        return ScalarInterval.top()
    if lo == -math.inf:
        may_be_neg_inf = True
        lo = -_F64_MAX
    if hi == math.inf:
        may_be_pos_inf = True
        hi = _F64_MAX
    draft = ScalarInterval(
        min=lo,
        max=hi,
        may_be_nan=may_be_nan,
        may_be_inf=may_be_pos_inf or may_be_neg_inf,
        may_flush_subnormal=False,
        may_be_pos_inf=may_be_pos_inf,
        may_be_neg_inf=may_be_neg_inf,
    )
    return ScalarInterval(
        min=draft.min,
        max=draft.max,
        may_be_nan=draft.may_be_nan,
        may_be_inf=draft.may_be_inf,
        may_flush_subnormal=draft.may_be_subnormal_in("fp8_e4m3"),
        may_be_pos_inf=draft.may_be_pos_inf,
        may_be_neg_inf=draft.may_be_neg_inf,
    )


def _widen_for_dtype(iv: ScalarInterval, dtype_name: str) -> ScalarInterval:
    if not iv.has_finite():
        return iv
    specs: dict[str, tuple[float, float, float]] = {
        "float16": (2.0**-9, 2.0**-24, FP16_MAX),
        "bfloat16": (2.0**-6, 2.0**-133, _F32_MAX),
        "float32": (2.0**-22, 2.0**-149, _F32_MAX),
        "float64": (2.0**-50, math.nextafter(0.0, 1.0), _F64_MAX),
    }
    if dtype_name not in specs:
        return iv
    rel_eps, min_sub, max_val = specs[dtype_name]
    if iv.min == 0.0 and iv.max == 0.0:
        lo, hi = 0.0, 0.0
    else:
        lo = _next_down(iv.min - max(abs(iv.min) * rel_eps, min_sub))
        hi = _next_up(iv.max + max(abs(iv.max) * rel_eps, min_sub))
    pos_inf = iv.may_be_pos_inf
    neg_inf = iv.may_be_neg_inf
    if hi > max_val:
        pos_inf = True
        hi = max_val
    if lo < -max_val:
        neg_inf = True
        lo = -max_val
    if lo > hi:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, iv.may_be_nan, pos_inf, neg_inf)


def _abs_iv(x: ScalarInterval) -> ScalarInterval:
    if x.has_finite():
        lo = 0.0 if x.min <= 0.0 <= x.max else min(abs(x.min), abs(x.max))
        hi = max(abs(x.min), abs(x.max))
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, x.may_be_nan, x.may_be_pos_inf or x.may_be_neg_inf, False)


def _neg_iv(x: ScalarInterval) -> ScalarInterval:
    lo, hi = (-x.max, -x.min) if x.has_finite() else (math.inf, -math.inf)
    return _finalize(lo, hi, x.may_be_nan, x.may_be_neg_inf, x.may_be_pos_inf)


def _sqrt_iv(x: ScalarInterval) -> ScalarInterval:
    nan = x.may_be_nan or x.may_be_neg_inf
    if x.has_finite():
        if x.min < 0.0:
            nan = True
        if x.max >= 0.0:
            a = max(0.0, x.min)
            lo = 0.0 if a == 0.0 else _next_down(math.sqrt(a))
            hi = _next_up(math.sqrt(x.max))
        else:
            lo, hi = math.inf, -math.inf
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, x.may_be_pos_inf, False)


def _exp_iv(x: ScalarInterval) -> ScalarInterval:
    pos_inf = x.may_be_pos_inf
    if x.has_finite():
        try:
            raw_lo = math.exp(x.min)
            lo = 0.0 if raw_lo == 0.0 else _next_down(raw_lo)
        except OverflowError:
            pos_inf = True
            lo = _F64_MAX
        try:
            raw_hi = math.exp(x.max)
            hi = _next_up(raw_hi)
        except OverflowError:
            pos_inf = True
            hi = _F64_MAX
    else:
        lo, hi = math.inf, -math.inf
    if x.may_be_neg_inf:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    return _finalize(lo, hi, x.may_be_nan, pos_inf, False)


def _log_iv(x: ScalarInterval) -> ScalarInterval:
    nan = x.may_be_nan or x.may_be_neg_inf
    neg_inf = False
    if x.has_finite():
        if x.min < 0.0:
            nan = True
        if x.min <= 0.0 <= x.max:
            neg_inf = True
        if x.max > 0.0:
            if x.min > 0.0:
                lo = _next_down(math.log(x.min))
            else:
                neg_inf = True
                lo = -_F64_MAX
            hi = _next_up(math.log(x.max))
        else:
            lo, hi = math.inf, -math.inf
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, x.may_be_pos_inf, neg_inf)


def _trig_unit_iv(x: ScalarInterval) -> ScalarInterval:
    nan = x.may_be_nan or x.may_be_inf
    lo, hi = (-1.0, 1.0) if x.has_finite() else (math.inf, -math.inf)
    return _finalize(lo, hi, nan, False, False)


def _tanh_iv(x: ScalarInterval) -> ScalarInterval:
    if x.has_finite():
        lo = max(-1.0, _next_down(math.tanh(x.min)))
        hi = min(1.0, _next_up(math.tanh(x.max)))
    else:
        lo, hi = math.inf, -math.inf
    if x.may_be_neg_inf:
        lo = min(lo, -1.0)
        hi = max(hi, -1.0)
    if x.may_be_pos_inf:
        hi = max(hi, 1.0)
        lo = min(lo, 1.0)
    return _finalize(lo, hi, x.may_be_nan, False, False)


def _add_iv(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval:
    nan = (
        a.may_be_nan
        or b.may_be_nan
        or (a.may_be_pos_inf and b.may_be_neg_inf)
        or (a.may_be_neg_inf and b.may_be_pos_inf)
    )
    pos_inf = a.may_be_pos_inf or b.may_be_pos_inf
    neg_inf = a.may_be_neg_inf or b.may_be_neg_inf
    if a.has_finite() and b.has_finite():
        raw_lo = a.min + b.min
        raw_hi = a.max + b.max
        if math.isinf(raw_lo):
            neg_inf = True
            lo = -_F64_MAX
        else:
            lo = _next_down(raw_lo)
        if math.isinf(raw_hi):
            pos_inf = True
            hi = _F64_MAX
        else:
            hi = _next_up(raw_hi)
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, pos_inf, neg_inf)


def _mul_iv(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval:
    nan = a.may_be_nan or b.may_be_nan
    pos_inf = False
    neg_inf = False
    if (a.may_be_inf and b.contains_zero()) or (b.may_be_inf and a.contains_zero()):
        nan = True
    a_pos = (a.has_finite() and a.max > 0.0) or a.may_be_pos_inf
    a_neg = (a.has_finite() and a.min < 0.0) or a.may_be_neg_inf
    b_pos = (b.has_finite() and b.max > 0.0) or b.may_be_pos_inf
    b_neg = (b.has_finite() and b.min < 0.0) or b.may_be_neg_inf
    if a.may_be_pos_inf:
        pos_inf |= b_pos
        neg_inf |= b_neg
    if a.may_be_neg_inf:
        neg_inf |= b_pos
        pos_inf |= b_neg
    if b.may_be_pos_inf:
        pos_inf |= a_pos
        neg_inf |= a_neg
    if b.may_be_neg_inf:
        neg_inf |= a_pos
        pos_inf |= a_neg

    if a.has_finite() and b.has_finite():
        lo, hi = math.inf, -math.inf
        for c in (a.min * b.min, a.min * b.max, a.max * b.min, a.max * b.max):
            if math.isnan(c):
                nan = True
            elif c == math.inf:
                pos_inf = True
                hi = _F64_MAX
            elif c == -math.inf:
                neg_inf = True
                lo = -_F64_MAX
            else:
                lo = min(lo, _next_down(c))
                hi = max(hi, _next_up(c))
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, pos_inf, neg_inf)


def _div_iv(a: ScalarInterval, b: ScalarInterval) -> tuple[ScalarInterval, bool]:
    div_by_zero = b.contains_zero()
    nan = a.may_be_nan or b.may_be_nan or (a.may_be_inf and b.may_be_inf)
    pos_inf = False
    neg_inf = False
    if div_by_zero:
        if a.contains_zero():
            nan = True
        a_nonzero = (a.has_finite() and (a.min < 0.0 or a.max > 0.0)) or a.may_be_inf
        if a_nonzero:
            pos_inf = True
            neg_inf = True
        if a.has_finite() and b.has_finite() and not (b.min == 0.0 and b.max == 0.0):
            lo, hi = -_F64_MAX, _F64_MAX
        else:
            lo, hi = math.inf, -math.inf
        return _finalize(lo, hi, nan, pos_inf, neg_inf), True

    b_pos = (b.has_finite() and b.max > 0.0) or b.may_be_pos_inf
    b_neg = (b.has_finite() and b.min < 0.0) or b.may_be_neg_inf
    if a.may_be_pos_inf:
        pos_inf |= b_pos
        neg_inf |= b_neg
    if a.may_be_neg_inf:
        neg_inf |= b_pos
        pos_inf |= b_neg

    if a.has_finite() and b.has_finite():
        lo, hi = math.inf, -math.inf
        for c in (a.min / b.min, a.min / b.max, a.max / b.min, a.max / b.max):
            if math.isnan(c):
                nan = True
            elif c == math.inf:
                pos_inf = True
                hi = _F64_MAX
            elif c == -math.inf:
                neg_inf = True
                lo = -_F64_MAX
            else:
                lo = min(lo, _next_down(c))
                hi = max(hi, _next_up(c))
    else:
        lo, hi = math.inf, -math.inf
    if a.has_finite() and b.may_be_inf:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    return _finalize(lo, hi, nan, pos_inf, neg_inf), False


def _max_iv(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval:
    nan = a.may_be_nan or b.may_be_nan
    pos_inf = a.may_be_pos_inf or b.may_be_pos_inf
    neg_inf = a.may_be_neg_inf and b.may_be_neg_inf
    if a.has_finite() and b.has_finite():
        lo, hi = max(a.min, b.min), max(a.max, b.max)
    elif a.has_finite() and b.may_be_neg_inf:
        lo, hi = a.min, a.max
    elif b.has_finite() and a.may_be_neg_inf:
        lo, hi = b.min, b.max
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, pos_inf, neg_inf)


def _min_iv(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval:
    nan = a.may_be_nan or b.may_be_nan
    neg_inf = a.may_be_neg_inf or b.may_be_neg_inf
    pos_inf = a.may_be_pos_inf and b.may_be_pos_inf
    if a.has_finite() and b.has_finite():
        lo, hi = min(a.min, b.min), min(a.max, b.max)
    elif a.has_finite() and b.may_be_pos_inf:
        lo, hi = a.min, a.max
    elif b.has_finite() and a.may_be_pos_inf:
        lo, hi = b.min, b.max
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, pos_inf, neg_inf)


def _sum_n_iv(item: ScalarInterval, count: int) -> ScalarInterval:
    if count <= 1:
        return item
    k = float(count)
    nan = item.may_be_nan or (item.may_be_pos_inf and item.may_be_neg_inf)
    pos_inf = item.may_be_pos_inf
    neg_inf = item.may_be_neg_inf
    if item.has_finite():
        raw_lo = item.min * k
        raw_hi = item.max * k
        lo = -_F64_MAX if math.isinf(raw_lo) else _next_down(raw_lo)
        hi = _F64_MAX if math.isinf(raw_hi) else _next_up(raw_hi)
        if math.isinf(raw_lo):
            neg_inf = True
        if math.isinf(raw_hi):
            pos_inf = True
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(lo, hi, nan, pos_inf, neg_inf)


def _prod_n_iv(item: ScalarInterval, count: int) -> ScalarInterval:
    if count <= 1:
        return item
    acc = item
    base = item
    rem = count - 1
    while rem > 0:
        if rem & 1:
            acc = _mul_iv(acc, base)
        rem >>= 1
        if rem > 0:
            base = _mul_iv(base, base)
    return acc


def _join_iv(a: ScalarInterval, b: ScalarInterval) -> ScalarInterval:
    if a.has_finite() and b.has_finite():
        lo, hi = min(a.min, b.min), max(a.max, b.max)
    elif a.has_finite():
        lo, hi = a.min, a.max
    elif b.has_finite():
        lo, hi = b.min, b.max
    else:
        lo, hi = math.inf, -math.inf
    return _finalize(
        lo,
        hi,
        a.may_be_nan or b.may_be_nan,
        a.may_be_pos_inf or b.may_be_pos_inf,
        a.may_be_neg_inf or b.may_be_neg_inf,
    )


@dataclass(frozen=True)
class PrecisionHazard:
    """One typed FP8/FP16/subnormal hazard discovered on a workload node."""

    node_output: str
    op_name: str
    format: str
    kind: str
    severity: str
    interval: ScalarInterval
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_output": self.node_output,
            "op_name": self.op_name,
            "format": self.format,
            "kind": self.kind,
            "severity": self.severity,
            "interval": self.interval.to_dict(),
            "message": self.message,
        }


@dataclass(frozen=True)
class PrecisionAuditReport:
    """Complete sound abstract-interpretation precision hazard audit report."""

    schema_version: str
    workload_identifier: str
    workload_sha256: str
    formats: tuple[str, ...]
    intervals: dict[str, ScalarInterval]
    hazards: tuple[PrecisionHazard, ...]
    total_hazards: int
    critical_hazards: int
    warning_hazards: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_identifier": self.workload_identifier,
            "workload_sha256": self.workload_sha256,
            "formats": list(self.formats),
            "intervals": {k: v.to_dict() for k, v in sorted(self.intervals.items())},
            "hazards": [h.to_dict() for h in self.hazards],
            "total_hazards": self.total_hazards,
            "critical_hazards": self.critical_hazards,
            "warning_hazards": self.warning_hazards,
        }


def audit_workload_precision(
    workload: Workload,
    *,
    input_bounds: Mapping[str, tuple[float, float] | ScalarInterval] | None = None,
    default_bounds: tuple[float, float] = (-1.0, 1.0),
    formats: Sequence[str] = ("fp8_e4m3", "fp8_e5m2", "fp16"),
) -> PrecisionAuditReport:
    """Run sound interval abstract interpretation over `workload` and report precision hazards."""
    workload.validate()
    audited_formats = tuple(formats)
    for fmt in audited_formats:
        if fmt not in FORMAT_SPECS:
            raise ValueError(
                f"Unsupported precision format {fmt!r}; expected one of {sorted(FORMAT_SPECS)}"
            )

    shapes: dict[str, tuple[int, ...]] = {inp.name: inp.shape for inp in workload.inputs}
    np_dtypes: dict[str, np.dtype[np.generic]] = {
        inp.name: np.dtype(inp.dtype) for inp in workload.inputs
    }
    env: dict[str, ScalarInterval] = {}
    for inp in workload.inputs:
        spec = input_bounds.get(inp.name) if input_bounds is not None else None
        if isinstance(spec, ScalarInterval):
            raw_in = spec
        elif spec is not None:
            raw_in = ScalarInterval.finite(float(spec[0]), float(spec[1]))
        else:
            raw_in = ScalarInterval.finite(float(default_bounds[0]), float(default_bounds[1]))
        env[inp.name] = _join_iv(raw_in, _widen_for_dtype(raw_in, np_dtypes[inp.name].name))

    hazards: list[PrecisionHazard] = []

    for node in workload.nodes:
        out_shape = infer_shape(node, shapes)
        out_dt = infer_dtype(node, np_dtypes)
        shapes[node.output] = out_shape
        np_dtypes[node.output] = out_dt

        div_by_zero = False
        op = node.op
        if op == "add":
            raw = _add_iv(env[node.inputs[0]], env[node.inputs[1]])
        elif op == "sub":
            raw = _add_iv(env[node.inputs[0]], _neg_iv(env[node.inputs[1]]))
        elif op == "mul":
            raw = _mul_iv(env[node.inputs[0]], env[node.inputs[1]])
        elif op == "div":
            raw, div_by_zero = _div_iv(env[node.inputs[0]], env[node.inputs[1]])
        elif op == "maximum":
            raw = _max_iv(env[node.inputs[0]], env[node.inputs[1]])
        elif op == "minimum":
            raw = _min_iv(env[node.inputs[0]], env[node.inputs[1]])
        elif op == "abs":
            raw = _abs_iv(env[node.inputs[0]])
        elif op == "neg":
            raw = _neg_iv(env[node.inputs[0]])
        elif op == "sqrt":
            raw = _sqrt_iv(env[node.inputs[0]])
        elif op == "exp":
            raw = _exp_iv(env[node.inputs[0]])
        elif op == "log":
            raw = _log_iv(env[node.inputs[0]])
        elif op in {"sin", "cos"}:
            raw = _trig_unit_iv(env[node.inputs[0]])
        elif op == "tanh":
            raw = _tanh_iv(env[node.inputs[0]])
        elif op == "square":
            x = env[node.inputs[0]]
            # x^2 is always >= 0 for finite x (tighter than x * x when x crosses 0).
            prod = _mul_iv(x, x)
            lo = 0.0 if x.has_finite() and x.min <= 0.0 <= x.max else prod.min
            raw = _finalize(lo, prod.max, prod.may_be_nan, prod.may_be_pos_inf, False)
        elif op in {"reshape", "transpose"}:
            raw = env[node.inputs[0]]
        elif op == "matmul":
            k_dim = shapes[node.inputs[0]][-1]
            term = _mul_iv(env[node.inputs[0]], env[node.inputs[1]])
            raw = _sum_n_iv(term, k_dim)
        elif op in {"sum", "mean", "prod", "max", "min"}:
            in_shape = shapes[node.inputs[0]]
            rank = len(in_shape)
            raw_axis = node.params.get("axis")
            if raw_axis is None:
                norm_axes = tuple(range(rank))
            elif isinstance(raw_axis, int):
                norm_axes = (raw_axis + rank if raw_axis < 0 else raw_axis,)
            else:
                norm_axes = tuple(int(a) + rank if int(a) < 0 else int(a) for a in raw_axis)
            r_count = 1
            for ax in norm_axes:
                r_count *= in_shape[ax]
            x = env[node.inputs[0]]
            if op == "sum":
                raw = _sum_n_iv(x, r_count)
            elif op == "mean":
                summed = _sum_n_iv(x, r_count)
                raw, _ = _div_iv(summed, ScalarInterval.finite(float(r_count), float(r_count)))
            elif op == "prod":
                raw = _prod_n_iv(x, r_count)
            else:
                raw = x
        else:
            raw = ScalarInterval.top()

        final_iv = _join_iv(raw, _widen_for_dtype(raw, out_dt.name))
        env[node.output] = final_iv

        if out_dt.kind == "f" or out_dt.name == "bfloat16":
            for fmt in audited_formats:
                max_f, min_n = FORMAT_SPECS[fmt]
                if div_by_zero:
                    hazards.append(
                        PrecisionHazard(
                            node_output=node.output,
                            op_name=op,
                            format=fmt,
                            kind="division_by_zero",
                            severity="critical",
                            interval=final_iv,
                            message=f"{node.output} ({op}) divisor interval contains 0.0 in {fmt}",
                        )
                    )
                if final_iv.may_be_nan:
                    hazards.append(
                        PrecisionHazard(
                            node_output=node.output,
                            op_name=op,
                            format=fmt,
                            kind="nan_propagation",
                            severity="critical",
                            interval=final_iv,
                            message=f"{node.output} ({op}) may produce or propagate NaN in {fmt}",
                        )
                    )
                if final_iv.may_overflow_in(fmt):
                    hazards.append(
                        PrecisionHazard(
                            node_output=node.output,
                            op_name=op,
                            format=fmt,
                            kind="overflow",
                            severity="critical",
                            interval=final_iv,
                            message=(
                                f"{node.output} ({op}) range [{final_iv.min}, {final_iv.max}] "
                                f"(inf={final_iv.may_be_inf}) exceeds {fmt} max_finite={max_f}"
                            ),
                        )
                    )
                if final_iv.may_be_subnormal_in(fmt):
                    hazards.append(
                        PrecisionHazard(
                            node_output=node.output,
                            op_name=op,
                            format=fmt,
                            kind="subnormal_flush",
                            severity="warning",
                            interval=final_iv,
                            message=(
                                f"{node.output} ({op}) range [{final_iv.min}, {final_iv.max}] "
                                f"intersects {fmt} subnormal band (0 < |x| < {min_n})"
                            ),
                        )
                    )

    critical = sum(1 for h in hazards if h.severity == "critical")
    warning = len(hazards) - critical
    return PrecisionAuditReport(
        schema_version=PRECISION_AUDIT_SCHEMA_VERSION,
        workload_identifier=workload.identifier,
        workload_sha256=workload.digest(),
        formats=audited_formats,
        intervals=env,
        hazards=tuple(hazards),
        total_hazards=len(hazards),
        critical_hazards=critical,
        warning_hazards=warning,
    )
