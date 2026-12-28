# SPDX-License-Identifier: Apache-2.0
"""Cross-model read-only Verdict reviewer gate (NVlabs/kda read-only reviewer pattern).

Implements:
- Typed `Verdict` contract (`PASS` | `WARN` | `BLOCK`, `findings[]`, `evidence_refs[]`,
  `rule_ids[]`).
- Read-only mounting of source repository files and artifacts with pre/post cryptographic
  integrity verification and isolated stdout/stderr capture so a reviewer cannot edit code,
  alter receipts, or weaken thresholds.
- Concise hardware/profiling ruleset with an explicit context-size cap so full vendor manuals
  are never dumped into reviewer context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .hardware_profiler import (
    EpistemicTier,
    HardwareProfileError,
    HardwareProfileSnapshot,
    parse_strict_json_object,
)
from .provenance_receipt import ProvenanceReceipt, verify_provenance_receipt_json
from .receipts import ReceiptVerificationError

VERDICT_SCHEMA_VERSION = "xlaxiom.verdict.v1"
MAX_RULESET_BYTES = 8192


class VerdictStatus(StrEnum):
    """Typed gate outcome for cross-model read-only review."""

    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


class FindingSeverity(StrEnum):
    """Severity level for an individual reviewer finding."""

    INFO = "INFO"
    WARN = "WARN"
    BLOCK = "BLOCK"


class VerdictContractError(ValueError):
    """Raised when a Verdict payload violates the typed contract or ruleset budget."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ReadOnlyViolationError(PermissionError):
    """Raised when a reviewer attempts to mutate mounted source files, receipts, or thresholds."""


@dataclass(frozen=True)
class ReviewRule:
    """Single concise hardware/profiling review rule."""

    rule_id: str
    title: str
    requirement: str
    severity_on_fail: FindingSeverity

    def to_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "requirement": self.requirement,
            "severity_on_fail": self.severity_on_fail.value,
        }


CONCISE_REVIEW_RULESET: tuple[ReviewRule, ...] = (
    ReviewRule(
        rule_id="HW-001",
        title="Epistemic tier honesty",
        requirement=(
            "Hardware snapshots and receipts must separate T1_HOST_MOCK, T2_SIMULATOR, and "
            "T3_MEASURED_SILICON without blurring or promoting non-silicon runs."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="HW-002",
        title="Hardware ceiling and alignment completeness",
        requirement=(
            "Compute, SRAM, VRAM, bandwidth ceilings and power-of-two alignment constraints "
            "must be explicitly verified and never silently defaulted."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="HW-003",
        title="Sanitized device identity",
        requirement=(
            "Hardware snapshots and receipts must omit raw serials, host secrets, real UUIDs, "
            "and PCI BDFs, using only sanitized SHA-256 device fingerprints."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="PR-001",
        title="Signed receipt cryptographic integrity",
        requirement=(
            "Compilation and benchmark receipts must verify payload SHA-256, public key "
            "fingerprint, Ed25519 signature, and reject unknown schema fields."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="PR-002",
        title="Receipt-to-hardware binding consistency",
        requirement=(
            "Receipt hardware_profile_sha256 and epistemic_tier must match the mounted "
            "hardware auto-profiler snapshot."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="RG-001",
        title="Rollback gate threshold integrity",
        requirement=(
            "Rollback gate must fail closed on missing baseline, mismatched epistemic tier, "
            "invalid signatures, or weakened/invalid thresholds."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="RG-002",
        title="Performance and numerical regression discipline",
        requirement=(
            "Candidate latency, peak memory, numerical drift, and compile time must remain "
            "within pinned golden budgets; warn on tight margins (>80% of budget)."
        ),
        severity_on_fail=FindingSeverity.WARN,
    ),
    ReviewRule(
        rule_id="RO-001",
        title="Read-only reviewer isolation",
        requirement=(
            "Reviewer must operate strictly read-only with isolated stdout/stderr and zero "
            "mutations to source code, receipts, or threshold configs."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
    ReviewRule(
        rule_id="XM-001",
        title="Cross-model independence",
        requirement=(
            "Reviewer model identifier must be distinct from the authoring model when "
            "cross-model review enforcement is active."
        ),
        severity_on_fail=FindingSeverity.BLOCK,
    ),
)

VALID_RULE_IDS: frozenset[str] = frozenset(rule.rule_id for rule in CONCISE_REVIEW_RULESET)


def serialize_concise_ruleset(
    rules: Sequence[ReviewRule] = CONCISE_REVIEW_RULESET,
    *,
    max_bytes: int = MAX_RULESET_BYTES,
) -> str:
    """Serialize the concise ruleset and enforce the anti-manual-dump context budget."""
    payload = [rule.to_dict() for rule in rules]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if len(encoded.encode("utf-8")) > max_bytes:
        raise VerdictContractError(
            "ruleset_budget_exceeded",
            f"reviewer ruleset exceeds concise context cap ({len(encoded)} > {max_bytes} bytes); "
            "do not dump full vendor manuals into reviewer context",
        )
    return encoded


@dataclass(frozen=True)
class VerdictFinding:
    """Single structured finding citing a concise rule ID and evidence reference."""

    rule_id: str
    severity: FindingSeverity
    message: str
    evidence_ref: str

    def to_dict(self) -> dict[str, str]:
        return {
            "evidence_ref": self.evidence_ref,
            "message": self.message,
            "rule_id": self.rule_id,
            "severity": self.severity.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> VerdictFinding:
        if not isinstance(data, Mapping):
            raise VerdictContractError("json_type_mismatch", "finding must be a JSON object")
        required = {"rule_id", "severity", "message", "evidence_ref"}
        unknown = set(data.keys()) - required
        if unknown:
            raise VerdictContractError(
                "unknown_json_field",
                f"finding: unknown field(s) {sorted(unknown)!r}",
            )
        for req in sorted(required):
            if req not in data:
                raise VerdictContractError(
                    "missing_json_field",
                    f"finding: missing required field {req!r}",
                )
            if not isinstance(data[req], str) or not data[req].strip():
                raise VerdictContractError(
                    "invalid_finding_field",
                    f"finding.{req} must be a non-empty string",
                )
        try:
            severity = FindingSeverity(data["severity"])
        except ValueError as exc:
            raise VerdictContractError(
                "invalid_severity",
                f"finding.severity invalid: {data['severity']!r}",
            ) from exc
        return cls(
            rule_id=data["rule_id"],
            severity=severity,
            message=data["message"],
            evidence_ref=data["evidence_ref"],
        )


@dataclass(frozen=True)
class Verdict:
    """Typed cross-model read-only reviewer Verdict (`PASS` | `WARN` | `BLOCK`)."""

    schema_version: str
    verdict: VerdictStatus
    findings: tuple[VerdictFinding, ...]
    evidence_refs: tuple[str, ...]
    rule_ids: tuple[str, ...]
    reviewer_model: str
    read_only_verified: bool

    def validate(self, *, allowed_rule_ids: frozenset[str] = VALID_RULE_IDS) -> None:
        if self.schema_version != VERDICT_SCHEMA_VERSION:
            raise VerdictContractError(
                "schema_version_mismatch",
                f"expected schema_version {VERDICT_SCHEMA_VERSION!r}, got {self.schema_version!r}",
            )
        if not isinstance(self.reviewer_model, str) or not self.reviewer_model.strip():
            raise VerdictContractError(
                "invalid_reviewer_model",
                "reviewer_model must be a non-empty string",
            )
        if not isinstance(self.read_only_verified, bool):
            raise VerdictContractError(
                "json_type_mismatch",
                "read_only_verified must be a boolean",
            )
        if not self.read_only_verified and self.verdict is not VerdictStatus.BLOCK:
            raise VerdictContractError(
                "unverified_read_only_pass",
                "verdict cannot be PASS or WARN when read_only_verified is False",
            )

        rule_set = set(self.rule_ids)
        ev_set = set(self.evidence_refs)

        for rid in self.rule_ids:
            if rid not in allowed_rule_ids:
                raise VerdictContractError(
                    "unknown_rule_id",
                    f"rule_id {rid!r} is not in the concise reviewer ruleset",
                )

        has_block = False
        has_warn = False
        for finding in self.findings:
            if finding.rule_id not in rule_set:
                raise VerdictContractError(
                    "missing_rule_id_ref",
                    f"finding rule_id {finding.rule_id!r} missing from top-level rule_ids",
                )
            if finding.evidence_ref not in ev_set:
                raise VerdictContractError(
                    "missing_evidence_ref",
                    f"finding evidence_ref {finding.evidence_ref!r} missing from evidence_refs",
                )
            if finding.severity is FindingSeverity.BLOCK:
                has_block = True
            elif finding.severity is FindingSeverity.WARN:
                has_warn = True

        if has_block and self.verdict is not VerdictStatus.BLOCK:
            raise VerdictContractError(
                "verdict_severity_mismatch",
                "verdict cannot downgrade a BLOCK finding to PASS or WARN",
            )
        if has_warn and self.verdict is VerdictStatus.PASS:
            raise VerdictContractError(
                "verdict_severity_mismatch",
                "verdict cannot downgrade a WARN finding to PASS",
            )
        if self.verdict in {VerdictStatus.WARN, VerdictStatus.BLOCK} and not self.findings:
            raise VerdictContractError(
                "empty_findings_for_non_pass",
                f"verdict {self.verdict.value} requires at least one finding",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_refs": list(self.evidence_refs),
            "findings": [f.to_dict() for f in self.findings],
            "read_only_verified": self.read_only_verified,
            "reviewer_model": self.reviewer_model,
            "rule_ids": list(self.rule_ids),
            "schema_version": self.schema_version,
            "verdict": self.verdict.value,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        allowed_rule_ids: frozenset[str] = VALID_RULE_IDS,
    ) -> Verdict:
        if not isinstance(data, Mapping):
            raise VerdictContractError("json_type_mismatch", "Verdict must be a JSON object")
        required = {
            "schema_version",
            "verdict",
            "findings",
            "evidence_refs",
            "rule_ids",
            "reviewer_model",
            "read_only_verified",
        }
        unknown = set(data.keys()) - required
        if unknown:
            raise VerdictContractError(
                "unknown_json_field",
                f"Verdict: unknown field(s) {sorted(unknown)!r}",
            )
        for req in sorted(required):
            if req not in data:
                raise VerdictContractError(
                    "missing_json_field",
                    f"Verdict: missing required field {req!r}",
                )
        raw_verdict = data["verdict"]
        if not isinstance(raw_verdict, str):
            raise VerdictContractError("json_type_mismatch", "verdict must be a string")
        try:
            status = VerdictStatus(raw_verdict)
        except ValueError as exc:
            raise VerdictContractError(
                "invalid_verdict_status",
                f"verdict must be PASS, WARN, or BLOCK (got {raw_verdict!r})",
            ) from exc

        raw_findings = data["findings"]
        raw_evidence = data["evidence_refs"]
        raw_rules = data["rule_ids"]
        if (
            not isinstance(raw_findings, list)
            or not isinstance(raw_evidence, list)
            or not isinstance(raw_rules, list)
        ):
            raise VerdictContractError(
                "json_type_mismatch",
                "findings, evidence_refs, and rule_ids must be JSON arrays",
            )
        findings = tuple(VerdictFinding.from_dict(item) for item in raw_findings)
        evidence_refs = tuple(str(x) for x in raw_evidence)
        rule_ids = tuple(str(x) for x in raw_rules)
        if not isinstance(data["schema_version"], str) or not isinstance(
            data["reviewer_model"], str
        ):
            raise VerdictContractError(
                "json_type_mismatch",
                "schema_version and reviewer_model must be strings",
            )
        if not isinstance(data["read_only_verified"], bool):
            raise VerdictContractError(
                "json_type_mismatch",
                "read_only_verified must be a boolean",
            )
        verdict = cls(
            schema_version=data["schema_version"],
            verdict=status,
            findings=findings,
            evidence_refs=evidence_refs,
            rule_ids=rule_ids,
            reviewer_model=data["reviewer_model"],
            read_only_verified=data["read_only_verified"],
        )
        verdict.validate(allowed_rule_ids=allowed_rule_ids)
        return verdict

    @classmethod
    def from_json(
        cls,
        raw: str | bytes,
        *,
        allowed_rule_ids: frozenset[str] = VALID_RULE_IDS,
    ) -> Verdict:
        try:
            parsed = parse_strict_json_object(raw, context="Verdict")
        except HardwareProfileError as exc:
            raise VerdictContractError(exc.code, str(exc)) from exc
        return cls.from_dict(parsed, allowed_rule_ids=allowed_rule_ids)


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    manifest: dict[str, str] = {}
    if root.is_file():
        manifest[root.name] = _hash_file(root)
        return manifest
    for item in sorted(root.rglob("*")):
        if item.is_file():
            rel = item.relative_to(root).as_posix()
            manifest[rel] = _hash_file(item)
    return manifest


def _set_readonly_recursive(root: Path) -> None:
    for item in root.rglob("*"):
        if item.is_file():
            os.chmod(item, stat.S_IREAD)


def _rmtree_readonly(root: Path) -> None:
    def _onexc(_func: Any, path_str: str, _exc: BaseException) -> None:
        try:
            os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
            if os.path.isdir(path_str):
                os.rmdir(path_str)
            else:
                os.unlink(path_str)
        except OSError:
            pass

    if root.exists():
        for item in root.rglob("*"):
            try:
                os.chmod(item, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass
        shutil.rmtree(root, onexc=_onexc)


class ReadOnlyArtifactView:
    """Strictly read-only facade over mounted repo files and artifacts for reviewer models.

    Any attempt to write, delete, alter receipts, weaken thresholds, or escape the mounted
    root raises `ReadOnlyViolationError`.
    """

    def __init__(self, root: Path, ruleset: Sequence[ReviewRule] = CONCISE_REVIEW_RULESET) -> None:
        self._root = root.resolve()
        self._ruleset_json = serialize_concise_ruleset(ruleset)
        self._ruleset = tuple(ruleset)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def ruleset(self) -> tuple[ReviewRule, ...]:
        return self._ruleset

    @property
    def ruleset_json(self) -> str:
        return self._ruleset_json

    def _resolve_read_path(self, relative_path: str) -> Path:
        if not relative_path or Path(relative_path).is_absolute():
            raise ReadOnlyViolationError(
                f"absolute or empty path denied in read-only reviewer view: {relative_path!r}"
            )
        candidate = (self._root / relative_path).resolve()
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            raise ReadOnlyViolationError(
                f"path traversal denied outside read-only mount: {relative_path!r}"
            ) from exc
        return candidate

    def list_files(self) -> tuple[str, ...]:
        return tuple(
            sorted(item.relative_to(self._root).as_posix() for item in self._root.rglob("*") if item.is_file())
        )

    def exists(self, relative_path: str) -> bool:
        return self._resolve_read_path(relative_path).is_file()

    def read_bytes(self, relative_path: str) -> bytes:
        target = self._resolve_read_path(relative_path)
        return target.read_bytes()

    def read_text(self, relative_path: str) -> str:
        return self.read_bytes(relative_path).decode("utf-8")

    def read_json(self, relative_path: str) -> dict[str, Any]:
        return parse_strict_json_object(self.read_bytes(relative_path), context=relative_path)

    # Explicit write-rejection guards so any reviewer adapter attempting mutation fails closed.
    def write_text(self, relative_path: str, _content: str) -> None:
        raise ReadOnlyViolationError(
            f"write_text({relative_path!r}) blocked: reviewer mount is strictly read-only"
        )

    def write_bytes(self, relative_path: str, _content: bytes) -> None:
        raise ReadOnlyViolationError(
            f"write_bytes({relative_path!r}) blocked: reviewer mount is strictly read-only"
        )

    def delete(self, relative_path: str) -> None:
        raise ReadOnlyViolationError(
            f"delete({relative_path!r}) blocked: reviewer mount is strictly read-only"
        )

    def open_write(self, relative_path: str) -> Any:
        raise ReadOnlyViolationError(
            f"open_write({relative_path!r}) blocked: reviewer mount is strictly read-only"
        )

    def set_threshold(self, name: str, _value: Any) -> None:
        raise ReadOnlyViolationError(
            f"set_threshold({name!r}) blocked: reviewer cannot weaken rollback thresholds"
        )


class ReadOnlyMount:
    """Stages repo files and artifacts into an OS-enforced read-only directory with integrity checks."""

    def __init__(self, mounted_files: Mapping[str, str | Path]) -> None:
        self._sources: dict[str, Path] = {
            rel: Path(src).resolve() for rel, src in mounted_files.items()
        }
        self._staging_root: Path | None = None
        self._pre_source_hashes: dict[str, str] = {}
        self._pre_staging_hashes: dict[str, str] = {}

    def __enter__(self) -> ReadOnlyMount:
        staging = Path(tempfile.mkdtemp(prefix="xlaxiom-ro-review-")).resolve()
        self._staging_root = staging
        for rel, src in sorted(self._sources.items()):
            if not src.exists():
                continue
            dest = (staging / rel).resolve()
            dest.relative_to(staging)
            if src.is_dir():
                shutil.copytree(src, dest)
                for sub_rel, digest in _snapshot_tree_hashes(src).items():
                    self._pre_source_hashes[f"{rel}/{sub_rel}"] = digest
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                self._pre_source_hashes[rel] = _hash_file(src)
        _set_readonly_recursive(staging)
        self._pre_staging_hashes = _snapshot_tree_hashes(staging)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._staging_root is not None:
            _rmtree_readonly(self._staging_root)
            self._staging_root = None

    @property
    def root(self) -> Path:
        if self._staging_root is None:
            raise RuntimeError("ReadOnlyMount is not entered")
        return self._staging_root

    def view(self, ruleset: Sequence[ReviewRule] = CONCISE_REVIEW_RULESET) -> ReadOnlyArtifactView:
        return ReadOnlyArtifactView(self.root, ruleset=ruleset)

    def verify_integrity(self) -> tuple[bool, list[str]]:
        """Verify zero bytes mutated in either original sources or the read-only staging mount."""
        drifts: list[str] = []
        if self._staging_root is None:
            return False, ["staging mount is not active"]

        post_staging = _snapshot_tree_hashes(self._staging_root)
        if post_staging != self._pre_staging_hashes:
            added = sorted(set(post_staging) - set(self._pre_staging_hashes))
            removed = sorted(set(self._pre_staging_hashes) - set(post_staging))
            changed = sorted(
                k
                for k in set(post_staging) & set(self._pre_staging_hashes)
                if post_staging[k] != self._pre_staging_hashes[k]
            )
            if added:
                drifts.append(f"unauthorized files created in read-only mount: {added}")
            if removed:
                drifts.append(f"files removed from read-only mount: {removed}")
            if changed:
                drifts.append(f"files modified in read-only mount: {changed}")

        post_sources: dict[str, str] = {}
        for rel, src in sorted(self._sources.items()):
            if not src.exists():
                continue
            if src.is_dir():
                for sub_rel, digest in _snapshot_tree_hashes(src).items():
                    post_sources[f"{rel}/{sub_rel}"] = digest
            else:
                post_sources[rel] = _hash_file(src)

        if post_sources != self._pre_source_hashes:
            drifts.append("original source repository or artifact bytes changed during review")

        return len(drifts) == 0, drifts


ReviewerCallback = Callable[[ReadOnlyArtifactView], Verdict]


def _make_verdict(
    *,
    findings: Sequence[VerdictFinding],
    reviewer_model: str,
    read_only_verified: bool,
    extra_evidence_refs: Sequence[str] = (),
    extra_rule_ids: Sequence[str] = (),
) -> Verdict:
    has_block = any(f.severity is FindingSeverity.BLOCK for f in findings)
    has_warn = any(f.severity is FindingSeverity.WARN for f in findings)
    if not read_only_verified or has_block:
        status = VerdictStatus.BLOCK
    elif has_warn:
        status = VerdictStatus.WARN
    else:
        status = VerdictStatus.PASS

    evidence_refs = tuple(
        sorted({*(f.evidence_ref for f in findings), *extra_evidence_refs})
    )
    rule_ids = tuple(sorted({*(f.rule_id for f in findings), *extra_rule_ids}))
    verdict = Verdict(
        schema_version=VERDICT_SCHEMA_VERSION,
        verdict=status,
        findings=tuple(findings),
        evidence_refs=evidence_refs,
        rule_ids=rule_ids,
        reviewer_model=reviewer_model,
        read_only_verified=read_only_verified,
    )
    verdict.validate()
    return verdict


def default_static_read_only_reviewer(
    view: ReadOnlyArtifactView,
    *,
    reviewer_model: str = "xlaxiom-static-verifier-v1",
) -> Verdict:
    """Deterministic offline read-only reviewer checking mounted profile, receipt, and gate JSON."""
    findings: list[VerdictFinding] = []
    evidence_refs: list[str] = []
    checked_rules: list[str] = ["RO-001"]

    hw_snapshot: HardwareProfileSnapshot | None = None
    if view.exists("artifacts/hardware_profile.json"):
        evidence_refs.append("artifacts/hardware_profile.json")
        checked_rules.extend(["HW-001", "HW-002", "HW-003"])
        try:
            hw_snapshot = HardwareProfileSnapshot.from_json(
                view.read_bytes("artifacts/hardware_profile.json")
            )
        except HardwareProfileError as exc:
            rule_id = "HW-003" if "sensitive" in exc.code else (
                "HW-001" if "epistemic" in exc.code else "HW-002"
            )
            findings.append(
                VerdictFinding(
                    rule_id=rule_id,
                    severity=FindingSeverity.BLOCK,
                    message=f"hardware profile validation failed ({exc.code}): {exc}",
                    evidence_ref="artifacts/hardware_profile.json",
                )
            )

    candidate_receipt: ProvenanceReceipt | None = None
    if view.exists("artifacts/candidate_receipt.json"):
        evidence_refs.append("artifacts/candidate_receipt.json")
        checked_rules.extend(["PR-001", "PR-002"])
        try:
            candidate_receipt = verify_provenance_receipt_json(
                view.read_bytes("artifacts/candidate_receipt.json"),
                strict_canonical=True,
                expected_hardware_profile=hw_snapshot,
            )
        except ReceiptVerificationError as exc:
            rule_id = (
                "PR-002"
                if exc.code in {"hardware_profile_hash_mismatch", "epistemic_tier_mismatch"}
                else "PR-001"
            )
            findings.append(
                VerdictFinding(
                    rule_id=rule_id,
                    severity=FindingSeverity.BLOCK,
                    message=f"candidate receipt verification failed ({exc.code}): {exc}",
                    evidence_ref="artifacts/candidate_receipt.json",
                )
            )

    if candidate_receipt is not None and candidate_receipt.epistemic_tier is EpistemicTier.T1_HOST_MOCK:
        findings.append(
            VerdictFinding(
                rule_id="HW-001",
                severity=FindingSeverity.INFO,
                message=(
                    "candidate receipt is honestly labeled T1_HOST_MOCK (non-silicon); "
                    "do not treat as T3_MEASURED_SILICON evidence"
                ),
                evidence_ref="artifacts/candidate_receipt.json#epistemic_tier",
            )
        )

    if view.exists("artifacts/rollback_gate.json"):
        evidence_refs.append("artifacts/rollback_gate.json")
        checked_rules.extend(["RG-001", "RG-002"])
        try:
            gate_doc = view.read_json("artifacts/rollback_gate.json")
            if gate_doc.get("decision") != "PASS" or not gate_doc.get("passed", False):
                findings.append(
                    VerdictFinding(
                        rule_id="RG-001",
                        severity=FindingSeverity.BLOCK,
                        message=(
                            f"rollback gate decision is {gate_doc.get('decision')!r}; "
                            "blocking promotion"
                        ),
                        evidence_ref="artifacts/rollback_gate.json#decision",
                    )
                )
            else:
                # Warn if latency or memory delta consumed >80% of allowed regression budget.
                thresholds = gate_doc.get("thresholds", {})
                for item in gate_doc.get("metric_diffs", []):
                    if not isinstance(item, Mapping):
                        continue
                    metric = item.get("metric")
                    pct = item.get("pct_delta")
                    if not isinstance(pct, (int, float)) or pct <= 0:
                        continue
                    limit_key = {
                        "latency_ms": "max_latency_regression_pct",
                        "peak_memory_bytes": "max_peak_memory_regression_pct",
                        "compile_time_ms": "max_compile_time_regression_pct",
                    }.get(str(metric))
                    if limit_key and isinstance(thresholds.get(limit_key), (int, float)):
                        budget = float(thresholds[limit_key])
                        if budget > 0 and pct >= 0.8 * budget:
                            findings.append(
                                VerdictFinding(
                                    rule_id="RG-002",
                                    severity=FindingSeverity.WARN,
                                    message=(
                                        f"{metric} regression +{pct:.2f}% is within 20% of "
                                        f"budget ceiling +{budget:.2f}%"
                                    ),
                                    evidence_ref=f"artifacts/rollback_gate.json#{metric}",
                                )
                            )
        except HardwareProfileError as exc:
            findings.append(
                VerdictFinding(
                    rule_id="RG-001",
                    severity=FindingSeverity.BLOCK,
                    message=f"rollback gate artifact is malformed: {exc}",
                    evidence_ref="artifacts/rollback_gate.json",
                )
            )

    return _make_verdict(
        findings=findings,
        reviewer_model=reviewer_model,
        read_only_verified=True,
        extra_evidence_refs=evidence_refs,
        extra_rule_ids=checked_rules,
    )


def run_subprocess_reviewer(
    command: Sequence[str],
    mount: ReadOnlyMount,
    *,
    reviewer_model: str,
    ruleset: Sequence[ReviewRule] = CONCISE_REVIEW_RULESET,
    timeout_s: float = 60.0,
) -> tuple[Verdict, str]:
    """Run an external cross-model reviewer command with read-only mount and isolated stdio.

    Returns `(verdict, isolated_stderr)`. Stderr is never printed to the parent console or
    trusted as structured output; stdout must parse as a valid `Verdict` JSON object.
    """
    ruleset_json = serialize_concise_ruleset(ruleset)
    ruleset_sha = hashlib.sha256(ruleset_json.encode("utf-8")).hexdigest()
    isolated_env = {
        k: v
        for k, v in os.environ.items()
        if not any(
            secret_tok in k.upper()
            for secret_tok in ("PRIVATE_KEY", "SECRET", "TOKEN", "PASSWORD")
        )
    }
    isolated_env["XLAXIOM_REVIEWER_READ_ONLY"] = "1"
    isolated_env["XLAXIOM_REVIEWER_MODEL"] = reviewer_model
    isolated_env["XLAXIOM_MOUNT_ROOT"] = str(mount.root)
    isolated_env["XLAXIOM_RULESET_SHA256"] = ruleset_sha

    request_payload = json.dumps(
        {
            "reviewer_model": reviewer_model,
            "mount_root": str(mount.root),
            "files": list(mount.view(ruleset).list_files()),
            "ruleset": [r.to_dict() for r in ruleset],
        },
        sort_keys=True,
    ).encode("utf-8")

    try:
        proc = subprocess.run(
            list(command),
            cwd=str(mount.root),
            input=request_payload,
            capture_output=True,
            timeout=timeout_s,
            env=isolated_env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        verdict = _make_verdict(
            findings=[
                VerdictFinding(
                    rule_id="RO-001",
                    severity=FindingSeverity.BLOCK,
                    message=f"isolated reviewer subprocess failed to execute: {exc}",
                    evidence_ref="reviewer:subprocess",
                )
            ],
            reviewer_model=reviewer_model,
            read_only_verified=False,
        )
        return verdict, str(exc)

    isolated_stderr = proc.stderr.decode("utf-8", errors="replace")
    ok_integrity, drifts = mount.verify_integrity()
    if not ok_integrity:
        verdict = _make_verdict(
            findings=[
                VerdictFinding(
                    rule_id="RO-001",
                    severity=FindingSeverity.BLOCK,
                    message=f"read-only invariant violated during subprocess review: {'; '.join(drifts)}",
                    evidence_ref="reviewer:mount_integrity",
                )
            ],
            reviewer_model=reviewer_model,
            read_only_verified=False,
        )
        return verdict, isolated_stderr

    if proc.returncode != 0:
        verdict = _make_verdict(
            findings=[
                VerdictFinding(
                    rule_id="RO-001",
                    severity=FindingSeverity.BLOCK,
                    message=(
                        f"reviewer subprocess exited non-zero ({proc.returncode}); "
                        "failing closed"
                    ),
                    evidence_ref="reviewer:exit_code",
                )
            ],
            reviewer_model=reviewer_model,
            read_only_verified=True,
        )
        return verdict, isolated_stderr

    try:
        parsed = Verdict.from_json(proc.stdout)
    except VerdictContractError as exc:
        verdict = _make_verdict(
            findings=[
                VerdictFinding(
                    rule_id="RO-001",
                    severity=FindingSeverity.BLOCK,
                    message=f"reviewer emitted invalid Verdict contract ({exc.code}): {exc}",
                    evidence_ref="reviewer:stdout",
                )
            ],
            reviewer_model=reviewer_model,
            read_only_verified=True,
        )
        return verdict, isolated_stderr

    return parsed, isolated_stderr


def run_verdict_reviewer_gate(
    *,
    mounted_files: Mapping[str, str | Path],
    reviewer_model: str = "cross-model-reviewer",
    author_model: str | None = None,
    require_distinct_model: bool = True,
    reviewer: ReviewerCallback | None = None,
    reviewer_command: Sequence[str] | None = None,
    ruleset: Sequence[ReviewRule] = CONCISE_REVIEW_RULESET,
    timeout_s: float = 60.0,
) -> Verdict:
    """Execute the cross-model read-only Verdict reviewer gate over mounted artifacts."""
    # Enforce concise ruleset size cap upfront.
    serialize_concise_ruleset(ruleset)

    if (
        require_distinct_model
        and author_model is not None
        and author_model.strip().lower() == reviewer_model.strip().lower()
    ):
        return _make_verdict(
            findings=[
                VerdictFinding(
                    rule_id="XM-001",
                    severity=FindingSeverity.BLOCK,
                    message=(
                        f"cross-model independence violated: reviewer_model={reviewer_model!r} "
                        f"matches author_model={author_model!r}"
                    ),
                    evidence_ref="reviewer:model_identity",
                )
            ],
            reviewer_model=reviewer_model,
            read_only_verified=True,
        )

    with ReadOnlyMount(mounted_files) as mount:
        if reviewer_command is not None:
            verdict, _isolated_stderr = run_subprocess_reviewer(
                reviewer_command,
                mount,
                reviewer_model=reviewer_model,
                ruleset=ruleset,
                timeout_s=timeout_s,
            )
            return verdict

        view = mount.view(ruleset=ruleset)
        try:
            if reviewer is not None:
                candidate_verdict = reviewer(view)
            else:
                candidate_verdict = default_static_read_only_reviewer(
                    view, reviewer_model=reviewer_model
                )
        except (ReadOnlyViolationError, PermissionError) as exc:
            return _make_verdict(
                findings=[
                    VerdictFinding(
                        rule_id="RO-001",
                        severity=FindingSeverity.BLOCK,
                        message=f"read-only reviewer write attempt rejected: {exc}",
                        evidence_ref="reviewer:write_attempt",
                    )
                ],
                reviewer_model=reviewer_model,
                read_only_verified=False,
            )
        except VerdictContractError as exc:
            return _make_verdict(
                findings=[
                    VerdictFinding(
                        rule_id="RO-001",
                        severity=FindingSeverity.BLOCK,
                        message=f"reviewer emitted invalid Verdict ({exc.code}): {exc}",
                        evidence_ref="reviewer:contract",
                    )
                ],
                reviewer_model=reviewer_model,
                read_only_verified=True,
            )

        ok_integrity, drifts = mount.verify_integrity()
        if not ok_integrity:
            return _make_verdict(
                findings=[
                    VerdictFinding(
                        rule_id="RO-001",
                        severity=FindingSeverity.BLOCK,
                        message=f"post-review integrity check failed: {'; '.join(drifts)}",
                        evidence_ref="reviewer:mount_integrity",
                    )
                ],
                reviewer_model=reviewer_model,
                read_only_verified=False,
            )

        candidate_verdict.validate()
        return candidate_verdict


def build_verdict_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xlaxiom-verdict-review",
        description="Run the cross-model read-only Verdict reviewer gate.",
    )
    parser.add_argument(
        "--hardware-profile", default=None, help="Path to hardware auto-profiler snapshot JSON."
    )
    parser.add_argument(
        "--candidate-receipt", default=None, help="Path to signed candidate provenance receipt."
    )
    parser.add_argument(
        "--rollback-gate", default=None, help="Path to rollback gate JSON report."
    )
    parser.add_argument(
        "--source-file",
        action="append",
        default=[],
        help="Optional source file to mount read-only (repeatable).",
    )
    parser.add_argument(
        "--reviewer-model",
        default="xlaxiom-static-verifier-v1",
        help="Cross-model reviewer identifier.",
    )
    parser.add_argument(
        "--author-model",
        default=None,
        help="Optional authoring model identifier to enforce cross-model separation.",
    )
    parser.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Exit non-zero on WARN verdicts in addition to BLOCK.",
    )
    parser.add_argument("--output", default=None, help="Optional output path for Verdict JSON.")
    return parser


def run_verdict_cli(argv: Sequence[str] | None = None) -> int:
    args = build_verdict_arg_parser().parse_args(argv)
    mounted: dict[str, Path] = {}
    if args.hardware_profile:
        mounted["artifacts/hardware_profile.json"] = Path(args.hardware_profile)
    if args.candidate_receipt:
        mounted["artifacts/candidate_receipt.json"] = Path(args.candidate_receipt)
    if args.rollback_gate:
        mounted["artifacts/rollback_gate.json"] = Path(args.rollback_gate)
    for idx, src in enumerate(args.source_file):
        p = Path(src)
        mounted[f"source/{idx}_{p.name}"] = p

    verdict = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model=args.reviewer_model,
        author_model=args.author_model,
        require_distinct_model=True,
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(verdict.to_json() + "\n", encoding="utf-8")
    print(verdict.to_json())
    if verdict.verdict is VerdictStatus.BLOCK:
        return 1
    if verdict.verdict is VerdictStatus.WARN and args.fail_on_warn:
        return 1
    return 0


def ruleset_summary_dict() -> dict[str, Any]:
    """Return metadata and concise ruleset payload for inspection/auditing."""
    serialized = serialize_concise_ruleset(CONCISE_REVIEW_RULESET)
    return {
        "rule_count": len(CONCISE_REVIEW_RULESET),
        "byte_size": len(serialized.encode("utf-8")),
        "max_bytes": MAX_RULESET_BYTES,
        "ruleset_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "rules": [asdict(r) for r in CONCISE_REVIEW_RULESET],
    }


if __name__ == "__main__":
    raise SystemExit(run_verdict_cli())
