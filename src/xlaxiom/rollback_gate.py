# SPDX-License-Identifier: Apache-2.0
"""Fail-closed CI/CD rollback gate comparing candidate vs. pinned golden provenance receipts.

Compares candidate and golden `xlaxiom.provenance-receipt.v1` receipts across:
- execution latency (`latency_ms`)
- peak memory footprint (`peak_memory_bytes`)
- numerical drift (`numerical_error_max_abs`, `numerical_error_max_ulp`)
- compile time (`compile_time_ms`)

Fails closed (decision = ROLLBACK, non-zero exit code) on any threshold breach, missing
baseline or candidate, mismatched epistemic tier, mismatched IR hash, or invalid Ed25519
signature / tampered receipt bytes.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .provenance_receipt import (
    ProvenanceReceipt,
    load_and_verify_provenance_receipt,
)
from .receipts import Ed25519Verifier, ReceiptVerificationError

ROLLBACK_GATE_SCHEMA_VERSION = "xlaxiom.rollback-gate.v1"


@dataclass(frozen=True)
class RollbackThresholds:
    """Explicit regression budgets for the fail-closed CI/CD rollback gate."""

    max_latency_regression_pct: float = 5.0
    max_peak_memory_regression_pct: float = 5.0
    max_compile_time_regression_pct: float = 10.0
    max_numerical_abs_error_increase: float = 1e-6
    max_numerical_ulp_increase: int = 0
    require_matching_ir: bool = True
    require_matching_hardware_profile: bool = False

    def validate(self) -> None:
        for name, val in (
            ("max_latency_regression_pct", self.max_latency_regression_pct),
            ("max_peak_memory_regression_pct", self.max_peak_memory_regression_pct),
            ("max_compile_time_regression_pct", self.max_compile_time_regression_pct),
            ("max_numerical_abs_error_increase", self.max_numerical_abs_error_increase),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be a non-negative finite number")
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0 (got {val!r})")
        if (
            isinstance(self.max_numerical_ulp_increase, bool)
            or not isinstance(self.max_numerical_ulp_increase, int)
            or self.max_numerical_ulp_increase < 0
        ):
            raise ValueError("max_numerical_ulp_increase must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateFailureReason:
    """Structured explanation for a single fail-closed rollback trigger."""

    code: str
    metric: str
    baseline_value: Any
    candidate_value: Any
    delta: Any
    limit: Any
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricDiff:
    """Per-metric delta between pinned golden baseline and candidate receipt."""

    metric: str
    baseline: float | int
    candidate: float | int
    abs_delta: float | int
    pct_delta: float | None
    limit_description: str
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackGateResult:
    """Complete structured diff summary and pass/rollback verdict for CI/CD artifacts."""

    schema_version: str
    decision: str  # "PASS" | "ROLLBACK"
    passed: bool
    exit_code: int
    reasons: tuple[GateFailureReason, ...]
    metric_diffs: tuple[MetricDiff, ...]
    baseline_summary: dict[str, Any] | None
    candidate_summary: dict[str, Any] | None
    thresholds: RollbackThresholds
    markdown_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision": self.decision,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "reasons": [r.to_dict() for r in self.reasons],
            "metric_diffs": [m.to_dict() for m in self.metric_diffs],
            "baseline_summary": self.baseline_summary,
            "candidate_summary": self.candidate_summary,
            "thresholds": self.thresholds.to_dict(),
            "markdown_summary": self.markdown_summary,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def _receipt_summary(receipt: ProvenanceReceipt) -> dict[str, Any]:
    return {
        "schema_version": receipt.schema_version,
        "payload_sha256": receipt.payload_sha256,
        "input_ir_sha256": receipt.input_ir_sha256,
        "compiler_commit_sha": receipt.compiler_commit_sha,
        "hardware_profile_sha256": receipt.hardware_profile_sha256,
        "epistemic_tier": receipt.epistemic_tier.value,
        "public_key_fingerprint_sha256": receipt.signature.public_key_fingerprint_sha256,
    }


def _pct_change(baseline: float, candidate: float) -> float | None:
    if baseline == 0.0:
        return 0.0 if candidate == 0.0 else None
    return ((candidate - baseline) / baseline) * 100.0


def _render_markdown(
    *,
    decision: str,
    reasons: Sequence[GateFailureReason],
    metric_diffs: Sequence[MetricDiff],
    baseline_summary: dict[str, Any] | None,
    candidate_summary: dict[str, Any] | None,
) -> str:
    """Render an ASCII-safe GitHub Flavored Markdown PR comment summary."""
    status_marker = "[PASS]" if decision == "PASS" else "[ROLLBACK]"
    lines = [
        f"## XLAxiom CI/CD Rollback Gate: {status_marker} {decision}",
        "",
    ]
    if baseline_summary is not None and candidate_summary is not None:
        lines.extend(
            [
                "| Field | Golden Baseline | Candidate |",
                "| :--- | :--- | :--- |",
                f"| Commit SHA | `{baseline_summary['compiler_commit_sha'][:12]}` | "
                f"`{candidate_summary['compiler_commit_sha'][:12]}` |",
                f"| Epistemic Tier | `{baseline_summary['epistemic_tier']}` | "
                f"`{candidate_summary['epistemic_tier']}` |",
                f"| Input IR SHA | `{baseline_summary['input_ir_sha256'][:12]}` | "
                f"`{candidate_summary['input_ir_sha256'][:12]}` |",
                f"| HW Profile SHA | `{baseline_summary['hardware_profile_sha256'][:12]}` | "
                f"`{candidate_summary['hardware_profile_sha256'][:12]}` |",
                f"| PubKey FP | `{baseline_summary['public_key_fingerprint_sha256'][:12]}` | "
                f"`{candidate_summary['public_key_fingerprint_sha256'][:12]}` |",
                "",
            ]
        )

    if metric_diffs:
        lines.extend(
            [
                "### Metric Comparison",
                "",
                "| Metric | Baseline | Candidate | Delta | % Delta | Limit | Status |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in metric_diffs:
            pct_str = "n/a" if m.pct_delta is None else f"{m.pct_delta:+.2f}%"
            status_str = "[OK]" if m.passed else "[FAIL]"
            lines.append(
                f"| `{m.metric}` | `{m.baseline}` | `{m.candidate}` | "
                f"`{m.abs_delta}` | `{pct_str}` | `{m.limit_description}` | {status_str} |"
            )
        lines.append("")

    if reasons:
        lines.extend(["### Rollback Reasons", ""])
        for reason in reasons:
            lines.append(f"- **[{reason.code}]** (`{reason.metric}`): {reason.message}")
        lines.append("")
    else:
        lines.append("All provenance, epistemic tier, signature, and regression checks passed.")
        lines.append("")

    return "\n".join(lines)


def _rollback_result(
    *,
    reasons: Sequence[GateFailureReason],
    metric_diffs: Sequence[MetricDiff],
    baseline_summary: dict[str, Any] | None,
    candidate_summary: dict[str, Any] | None,
    thresholds: RollbackThresholds,
) -> RollbackGateResult:
    passed = len(reasons) == 0
    decision = "PASS" if passed else "ROLLBACK"
    exit_code = 0 if passed else 1
    md = _render_markdown(
        decision=decision,
        reasons=reasons,
        metric_diffs=metric_diffs,
        baseline_summary=baseline_summary,
        candidate_summary=candidate_summary,
    )
    return RollbackGateResult(
        schema_version=ROLLBACK_GATE_SCHEMA_VERSION,
        decision=decision,
        passed=passed,
        exit_code=exit_code,
        reasons=tuple(reasons),
        metric_diffs=tuple(metric_diffs),
        baseline_summary=baseline_summary,
        candidate_summary=candidate_summary,
        thresholds=thresholds,
        markdown_summary=md,
    )


def evaluate_rollback_gate_receipts(
    baseline: ProvenanceReceipt | None,
    candidate: ProvenanceReceipt | None,
    *,
    thresholds: RollbackThresholds | None = None,
    expected_public_key_fingerprint_sha256: str | None = None,
    ed25519_verifier: Ed25519Verifier | None = None,
) -> RollbackGateResult:
    """Fail-closed comparison of verified golden baseline and candidate receipts."""
    cfg = thresholds or RollbackThresholds()
    try:
        cfg.validate()
    except ValueError as exc:
        return _rollback_result(
            reasons=[
                GateFailureReason(
                    code="invalid_thresholds",
                    metric="thresholds",
                    baseline_value=None,
                    candidate_value=None,
                    delta=None,
                    limit=None,
                    message=str(exc),
                )
            ],
            metric_diffs=[],
            baseline_summary=None,
            candidate_summary=None,
            thresholds=RollbackThresholds(),
        )

    reasons: list[GateFailureReason] = []
    if baseline is None:
        reasons.append(
            GateFailureReason(
                code="missing_baseline",
                metric="baseline",
                baseline_value=None,
                candidate_value=None,
                delta=None,
                limit="required",
                message="pinned golden baseline receipt is missing",
            )
        )
    if candidate is None:
        reasons.append(
            GateFailureReason(
                code="missing_candidate",
                metric="candidate",
                baseline_value=None,
                candidate_value=None,
                delta=None,
                limit="required",
                message="candidate receipt is missing",
            )
        )
    if reasons:
        return _rollback_result(
            reasons=reasons,
            metric_diffs=[],
            baseline_summary=None,
            candidate_summary=None,
            thresholds=cfg,
        )

    assert baseline is not None and candidate is not None
    baseline_summary: dict[str, Any] | None = None
    candidate_summary: dict[str, Any] | None = None

    try:
        baseline.verify(
            expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
            ed25519_verifier=ed25519_verifier,
        )
        baseline_summary = _receipt_summary(baseline)
    except ReceiptVerificationError as exc:
        reasons.append(
            GateFailureReason(
                code="invalid_baseline_receipt",
                metric="baseline.signature",
                baseline_value=exc.code,
                candidate_value=None,
                delta=None,
                limit="verified",
                message=f"golden baseline receipt failed verification ({exc.code}): {exc}",
            )
        )

    try:
        candidate.verify(
            expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
            ed25519_verifier=ed25519_verifier,
        )
        candidate_summary = _receipt_summary(candidate)
    except ReceiptVerificationError as exc:
        reasons.append(
            GateFailureReason(
                code="invalid_candidate_receipt",
                metric="candidate.signature",
                baseline_value=None,
                candidate_value=exc.code,
                delta=None,
                limit="verified",
                message=f"candidate receipt failed verification ({exc.code}): {exc}",
            )
        )

    if reasons:
        return _rollback_result(
            reasons=reasons,
            metric_diffs=[],
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
            thresholds=cfg,
        )

    # Mandatory epistemic tier match (never blur T1/T2/T3 across baseline and candidate).
    if baseline.epistemic_tier is not candidate.epistemic_tier:
        reasons.append(
            GateFailureReason(
                code="epistemic_tier_mismatch",
                metric="epistemic_tier",
                baseline_value=baseline.epistemic_tier.value,
                candidate_value=candidate.epistemic_tier.value,
                delta=f"{baseline.epistemic_tier.value} != {candidate.epistemic_tier.value}",
                limit="exact_match",
                message=(
                    f"epistemic tier mismatch: baseline={baseline.epistemic_tier.value} "
                    f"vs candidate={candidate.epistemic_tier.value}"
                ),
            )
        )

    if cfg.require_matching_ir and baseline.input_ir_sha256 != candidate.input_ir_sha256:
        reasons.append(
            GateFailureReason(
                code="input_ir_mismatch",
                metric="input_ir_sha256",
                baseline_value=baseline.input_ir_sha256,
                candidate_value=candidate.input_ir_sha256,
                delta="mismatch",
                limit="exact_match",
                message="candidate input_ir_sha256 does not match golden baseline",
            )
        )

    if (
        cfg.require_matching_hardware_profile
        and baseline.hardware_profile_sha256 != candidate.hardware_profile_sha256
    ):
        reasons.append(
            GateFailureReason(
                code="hardware_profile_mismatch",
                metric="hardware_profile_sha256",
                baseline_value=baseline.hardware_profile_sha256,
                candidate_value=candidate.hardware_profile_sha256,
                delta="mismatch",
                limit="exact_match",
                message="candidate hardware_profile_sha256 does not match golden baseline",
            )
        )

    b_m = baseline.metrics
    c_m = candidate.metrics
    metric_diffs: list[MetricDiff] = []

    # 1. Latency regression check.
    lat_delta = c_m.latency_ms - b_m.latency_ms
    lat_pct = _pct_change(b_m.latency_ms, c_m.latency_ms)
    lat_ok = (lat_pct is not None and lat_pct <= cfg.max_latency_regression_pct) or (
        b_m.latency_ms == 0.0 and c_m.latency_ms == 0.0
    )
    metric_diffs.append(
        MetricDiff(
            metric="latency_ms",
            baseline=b_m.latency_ms,
            candidate=c_m.latency_ms,
            abs_delta=round(lat_delta, 9),
            pct_delta=round(lat_pct, 4) if lat_pct is not None else None,
            limit_description=f"<= +{cfg.max_latency_regression_pct:.2f}%",
            passed=lat_ok,
        )
    )
    if not lat_ok:
        reasons.append(
            GateFailureReason(
                code="latency_regression",
                metric="latency_ms",
                baseline_value=b_m.latency_ms,
                candidate_value=c_m.latency_ms,
                delta=lat_pct,
                limit=cfg.max_latency_regression_pct,
                message=(
                    f"latency regressed from {b_m.latency_ms} ms to {c_m.latency_ms} ms "
                    f"(limit <= +{cfg.max_latency_regression_pct:.2f}%)"
                ),
            )
        )

    # 2. Peak memory regression check.
    mem_delta = c_m.peak_memory_bytes - b_m.peak_memory_bytes
    mem_pct = _pct_change(float(b_m.peak_memory_bytes), float(c_m.peak_memory_bytes))
    mem_ok = (mem_pct is not None and mem_pct <= cfg.max_peak_memory_regression_pct) or (
        b_m.peak_memory_bytes == 0 and c_m.peak_memory_bytes == 0
    )
    metric_diffs.append(
        MetricDiff(
            metric="peak_memory_bytes",
            baseline=b_m.peak_memory_bytes,
            candidate=c_m.peak_memory_bytes,
            abs_delta=mem_delta,
            pct_delta=round(mem_pct, 4) if mem_pct is not None else None,
            limit_description=f"<= +{cfg.max_peak_memory_regression_pct:.2f}%",
            passed=mem_ok,
        )
    )
    if not mem_ok:
        reasons.append(
            GateFailureReason(
                code="peak_memory_regression",
                metric="peak_memory_bytes",
                baseline_value=b_m.peak_memory_bytes,
                candidate_value=c_m.peak_memory_bytes,
                delta=mem_pct,
                limit=cfg.max_peak_memory_regression_pct,
                message=(
                    f"peak memory regressed from {b_m.peak_memory_bytes} B to "
                    f"{c_m.peak_memory_bytes} B "
                    f"(limit <= +{cfg.max_peak_memory_regression_pct:.2f}%)"
                ),
            )
        )

    # 3. Numerical drift (max absolute error) check.
    abs_err_delta = c_m.numerical_error_max_abs - b_m.numerical_error_max_abs
    abs_err_pct = _pct_change(b_m.numerical_error_max_abs, c_m.numerical_error_max_abs)
    abs_err_ok = abs_err_delta <= cfg.max_numerical_abs_error_increase
    metric_diffs.append(
        MetricDiff(
            metric="numerical_error_max_abs",
            baseline=b_m.numerical_error_max_abs,
            candidate=c_m.numerical_error_max_abs,
            abs_delta=abs_err_delta,
            pct_delta=round(abs_err_pct, 4) if abs_err_pct is not None else None,
            limit_description=f"delta <= +{cfg.max_numerical_abs_error_increase:.3e}",
            passed=abs_err_ok,
        )
    )
    if not abs_err_ok:
        reasons.append(
            GateFailureReason(
                code="numerical_abs_drift",
                metric="numerical_error_max_abs",
                baseline_value=b_m.numerical_error_max_abs,
                candidate_value=c_m.numerical_error_max_abs,
                delta=abs_err_delta,
                limit=cfg.max_numerical_abs_error_increase,
                message=(
                    f"numerical max abs error increased from {b_m.numerical_error_max_abs:.3e} "
                    f"to {c_m.numerical_error_max_abs:.3e} "
                    f"(limit delta <= +{cfg.max_numerical_abs_error_increase:.3e})"
                ),
            )
        )

    # 4. Numerical drift (max ULP error) check.
    ulp_delta = c_m.numerical_error_max_ulp - b_m.numerical_error_max_ulp
    ulp_pct = _pct_change(float(b_m.numerical_error_max_ulp), float(c_m.numerical_error_max_ulp))
    ulp_ok = ulp_delta <= cfg.max_numerical_ulp_increase
    metric_diffs.append(
        MetricDiff(
            metric="numerical_error_max_ulp",
            baseline=b_m.numerical_error_max_ulp,
            candidate=c_m.numerical_error_max_ulp,
            abs_delta=ulp_delta,
            pct_delta=round(ulp_pct, 4) if ulp_pct is not None else None,
            limit_description=f"delta <= +{cfg.max_numerical_ulp_increase} ULP",
            passed=ulp_ok,
        )
    )
    if not ulp_ok:
        reasons.append(
            GateFailureReason(
                code="numerical_ulp_drift",
                metric="numerical_error_max_ulp",
                baseline_value=b_m.numerical_error_max_ulp,
                candidate_value=c_m.numerical_error_max_ulp,
                delta=ulp_delta,
                limit=cfg.max_numerical_ulp_increase,
                message=(
                    f"numerical max ULP error increased from {b_m.numerical_error_max_ulp} "
                    f"to {c_m.numerical_error_max_ulp} "
                    f"(limit delta <= +{cfg.max_numerical_ulp_increase} ULP)"
                ),
            )
        )

    # 5. Compile time regression check.
    comp_delta = c_m.compile_time_ms - b_m.compile_time_ms
    comp_pct = _pct_change(b_m.compile_time_ms, c_m.compile_time_ms)
    comp_ok = (comp_pct is not None and comp_pct <= cfg.max_compile_time_regression_pct) or (
        b_m.compile_time_ms == 0.0 and c_m.compile_time_ms == 0.0
    )
    metric_diffs.append(
        MetricDiff(
            metric="compile_time_ms",
            baseline=b_m.compile_time_ms,
            candidate=c_m.compile_time_ms,
            abs_delta=round(comp_delta, 9),
            pct_delta=round(comp_pct, 4) if comp_pct is not None else None,
            limit_description=f"<= +{cfg.max_compile_time_regression_pct:.2f}%",
            passed=comp_ok,
        )
    )
    if not comp_ok:
        reasons.append(
            GateFailureReason(
                code="compile_time_regression",
                metric="compile_time_ms",
                baseline_value=b_m.compile_time_ms,
                candidate_value=c_m.compile_time_ms,
                delta=comp_pct,
                limit=cfg.max_compile_time_regression_pct,
                message=(
                    f"compile time regressed from {b_m.compile_time_ms} ms to "
                    f"{c_m.compile_time_ms} ms "
                    f"(limit <= +{cfg.max_compile_time_regression_pct:.2f}%)"
                ),
            )
        )

    return _rollback_result(
        reasons=reasons,
        metric_diffs=metric_diffs,
        baseline_summary=baseline_summary,
        candidate_summary=candidate_summary,
        thresholds=cfg,
    )


def evaluate_rollback_gate_files(
    baseline_path: str | Path | None,
    candidate_path: str | Path | None,
    *,
    thresholds: RollbackThresholds | None = None,
    expected_public_key_fingerprint_sha256: str | None = None,
    strict_canonical: bool = True,
    ed25519_verifier: Ed25519Verifier | None = None,
) -> RollbackGateResult:
    """Load, verify signatures, and evaluate baseline vs. candidate receipt JSON files."""
    cfg = thresholds or RollbackThresholds()
    try:
        cfg.validate()
    except ValueError as exc:
        return _rollback_result(
            reasons=[
                GateFailureReason(
                    code="invalid_thresholds",
                    metric="thresholds",
                    baseline_value=None,
                    candidate_value=None,
                    delta=None,
                    limit=None,
                    message=str(exc),
                )
            ],
            metric_diffs=[],
            baseline_summary=None,
            candidate_summary=None,
            thresholds=RollbackThresholds(),
        )

    reasons: list[GateFailureReason] = []
    baseline_receipt: ProvenanceReceipt | None = None
    candidate_receipt: ProvenanceReceipt | None = None

    if baseline_path is None or not Path(baseline_path).is_file():
        reasons.append(
            GateFailureReason(
                code="missing_baseline",
                metric="baseline",
                baseline_value=str(baseline_path) if baseline_path is not None else None,
                candidate_value=None,
                delta=None,
                limit="existing_file",
                message=f"pinned golden baseline receipt not found: {baseline_path!r}",
            )
        )
    else:
        try:
            baseline_receipt = load_and_verify_provenance_receipt(
                baseline_path,
                strict_canonical=strict_canonical,
                expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
                ed25519_verifier=ed25519_verifier,
            )
        except ReceiptVerificationError as exc:
            reasons.append(
                GateFailureReason(
                    code="invalid_baseline_receipt",
                    metric="baseline.signature",
                    baseline_value=exc.code,
                    candidate_value=None,
                    delta=None,
                    limit="verified",
                    message=f"golden baseline receipt invalid ({exc.code}): {exc}",
                )
            )

    if candidate_path is None or not Path(candidate_path).is_file():
        reasons.append(
            GateFailureReason(
                code="missing_candidate",
                metric="candidate",
                baseline_value=None,
                candidate_value=str(candidate_path) if candidate_path is not None else None,
                delta=None,
                limit="existing_file",
                message=f"candidate receipt not found: {candidate_path!r}",
            )
        )
    else:
        try:
            candidate_receipt = load_and_verify_provenance_receipt(
                candidate_path,
                strict_canonical=strict_canonical,
                expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
                ed25519_verifier=ed25519_verifier,
            )
        except ReceiptVerificationError as exc:
            reasons.append(
                GateFailureReason(
                    code="invalid_candidate_receipt",
                    metric="candidate.signature",
                    baseline_value=None,
                    candidate_value=exc.code,
                    delta=None,
                    limit="verified",
                    message=f"candidate receipt invalid ({exc.code}): {exc}",
                )
            )

    if reasons:
        return _rollback_result(
            reasons=reasons,
            metric_diffs=[],
            baseline_summary=_receipt_summary(baseline_receipt) if baseline_receipt else None,
            candidate_summary=_receipt_summary(candidate_receipt) if candidate_receipt else None,
            thresholds=cfg,
        )

    return evaluate_rollback_gate_receipts(
        baseline_receipt,
        candidate_receipt,
        thresholds=cfg,
        expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
        ed25519_verifier=ed25519_verifier,
    )


def build_rollback_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xlaxiom-rollback-gate",
        description="Fail-closed CI/CD rollback gate for signed provenance receipts.",
    )
    parser.add_argument("--baseline", required=True, help="Pinned golden baseline receipt JSON.")
    parser.add_argument("--candidate", required=True, help="Candidate provenance receipt JSON.")
    parser.add_argument(
        "--max-latency-pct", type=float, default=5.0, help="Max latency regression percentage."
    )
    parser.add_argument(
        "--max-memory-pct", type=float, default=5.0, help="Max peak memory regression percentage."
    )
    parser.add_argument(
        "--max-compile-pct",
        type=float,
        default=10.0,
        help="Max compile-time regression percentage.",
    )
    parser.add_argument(
        "--max-abs-error-delta",
        type=float,
        default=1e-6,
        help="Max allowed increase in max absolute numerical error.",
    )
    parser.add_argument(
        "--max-ulp-increase",
        type=int,
        default=0,
        help="Max allowed increase in ULP numerical error.",
    )
    parser.add_argument(
        "--allow-different-ir",
        action="store_true",
        help="Allow candidate input_ir_sha256 to differ from golden baseline.",
    )
    parser.add_argument(
        "--require-matching-hardware",
        action="store_true",
        help="Require identical hardware_profile_sha256 between baseline and candidate.",
    )
    parser.add_argument(
        "--expected-pubkey-fingerprint",
        default=None,
        help="Optional pinned 64-hex Ed25519 public key fingerprint required for both receipts.",
    )
    parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Allow non-canonical JSON whitespace while keeping signature/schema checks strict.",
    )
    parser.add_argument("--output-json", default=None, help="Optional structured diff JSON path.")
    parser.add_argument(
        "--output-md", default=None, help="Optional PR comment Markdown summary path."
    )
    return parser


def run_rollback_gate_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the standalone CI/CD rollback gate CLI."""
    args = build_rollback_arg_parser().parse_args(argv)
    thresholds = RollbackThresholds(
        max_latency_regression_pct=args.max_latency_pct,
        max_peak_memory_regression_pct=args.max_memory_pct,
        max_compile_time_regression_pct=args.max_compile_pct,
        max_numerical_abs_error_increase=args.max_abs_error_delta,
        max_numerical_ulp_increase=args.max_ulp_increase,
        require_matching_ir=not args.allow_different_ir,
        require_matching_hardware_profile=bool(args.require_matching_hardware),
    )
    result = evaluate_rollback_gate_files(
        args.baseline,
        args.candidate,
        thresholds=thresholds,
        expected_public_key_fingerprint_sha256=args.expected_pubkey_fingerprint,
        strict_canonical=not args.non_strict,
    )
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(result.to_json() + "\n", encoding="utf-8")
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(result.markdown_summary, encoding="utf-8")
    print(result.to_json())
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(run_rollback_gate_cli())
