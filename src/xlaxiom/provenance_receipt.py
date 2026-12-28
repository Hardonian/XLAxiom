# SPDX-License-Identifier: Apache-2.0
"""Signed compilation and benchmark provenance receipts (`xlaxiom.provenance-receipt.v1`).

Binds:
- input IR/graph SHA-256 hash
- compiler/git commit SHA
- hardware auto-profiler snapshot SHA-256 hash
- exact lowering/kernel flags
- measured output metrics (latency, peak memory, numerical error vs. reference, compile time)
- strict epistemic tier (T1_HOST_MOCK | T2_SIMULATOR | T3_MEASURED_SILICON)
- Ed25519 signature + SHA-256 public key fingerprint

Verification is strictly fail-closed: rejects unknown schema fields, duplicate keys,
non-canonical bytes (when strict), digest mismatches, fingerprint mismatches, and invalid
or missing Ed25519 signatures.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .hardware_profiler import (
    EpistemicTier,
    HardwareProfileError,
    HardwareProfileSnapshot,
    canonical_json_str,
    load_hardware_profile,
    parse_strict_json_object,
)
from .receipts import (
    Ed25519Verifier,
    ReceiptVerificationError,
    _ct_eq_bytes,
    _decode_lower_hex32,
    _decode_lower_hex_exact,
    _ed25519_verify_via_openssl,
    _validate_git_commit_sha,
    sign_ed25519_with_openssl,
)

PROVENANCE_RECEIPT_SCHEMA_VERSION = "xlaxiom.provenance-receipt.v1"
PROVENANCE_RECEIPT_PAYLOAD_DOMAIN = b"xlaxiom.provenance-receipt.v1\x00"
PROVENANCE_RECEIPT_ED25519_DOMAIN = b"xlaxiom.provenance-receipt.v1.ed25519\x00"
ED25519_ALGORITHM = "ed25519"

FlagValue = str | int | bool


def _norm_float(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _require_nonneg_finite_float(raw: object, field: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ReceiptVerificationError(
            "json_type_mismatch",
            f"{field}: expected non-negative finite number",
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ReceiptVerificationError(
            "invalid_metric_value",
            f"{field}: expected finite value >= 0, got {raw!r}",
        )
    return _norm_float(val)


def _require_nonneg_int(raw: object, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ReceiptVerificationError(
            "json_type_mismatch",
            f"{field}: expected non-negative integer",
        )
    if raw < 0:
        raise ReceiptVerificationError(
            "invalid_metric_value",
            f"{field}: expected integer >= 0, got {raw!r}",
        )
    return raw


def compute_public_key_fingerprint_sha256(public_key_hex: str) -> str:
    """Compute lowercase SHA-256 fingerprint over a raw 32-byte Ed25519 public key."""
    pub_bytes = _decode_lower_hex32(public_key_hex, "signature.public_key_hex")
    return hashlib.sha256(pub_bytes).hexdigest()


@dataclass(frozen=True)
class ProvenanceMetrics:
    """Measured output performance and numerical fidelity metrics."""

    latency_ms: float
    peak_memory_bytes: int
    numerical_error_max_abs: float
    numerical_error_max_ulp: int
    compile_time_ms: float

    def validate(self) -> None:
        _require_nonneg_finite_float(self.latency_ms, "metrics.latency_ms")
        _require_nonneg_int(self.peak_memory_bytes, "metrics.peak_memory_bytes")
        _require_nonneg_finite_float(
            self.numerical_error_max_abs, "metrics.numerical_error_max_abs"
        )
        _require_nonneg_int(self.numerical_error_max_ulp, "metrics.numerical_error_max_ulp")
        _require_nonneg_finite_float(self.compile_time_ms, "metrics.compile_time_ms")

    def to_dict(self) -> dict[str, Any]:
        return {
            "compile_time_ms": _norm_float(self.compile_time_ms),
            "latency_ms": _norm_float(self.latency_ms),
            "numerical_error_max_abs": _norm_float(self.numerical_error_max_abs),
            "numerical_error_max_ulp": self.numerical_error_max_ulp,
            "peak_memory_bytes": self.peak_memory_bytes,
        }

    @classmethod
    def from_dict(cls, data: object) -> ProvenanceMetrics:
        if not isinstance(data, Mapping):
            raise ReceiptVerificationError("json_type_mismatch", "metrics must be a JSON object")
        required = {
            "latency_ms",
            "peak_memory_bytes",
            "numerical_error_max_abs",
            "numerical_error_max_ulp",
            "compile_time_ms",
        }
        unknown = set(data.keys()) - required
        if unknown:
            raise ReceiptVerificationError(
                "unknown_json_field",
                f"metrics: unknown field(s) {sorted(unknown)!r}",
            )
        for req in sorted(required):
            if req not in data:
                raise ReceiptVerificationError(
                    "missing_json_field",
                    f"metrics: missing required field {req!r}",
                )
        metrics = cls(
            latency_ms=_require_nonneg_finite_float(data["latency_ms"], "metrics.latency_ms"),
            peak_memory_bytes=_require_nonneg_int(
                data["peak_memory_bytes"], "metrics.peak_memory_bytes"
            ),
            numerical_error_max_abs=_require_nonneg_finite_float(
                data["numerical_error_max_abs"], "metrics.numerical_error_max_abs"
            ),
            numerical_error_max_ulp=_require_nonneg_int(
                data["numerical_error_max_ulp"], "metrics.numerical_error_max_ulp"
            ),
            compile_time_ms=_require_nonneg_finite_float(
                data["compile_time_ms"], "metrics.compile_time_ms"
            ),
        )
        metrics.validate()
        return metrics


@dataclass(frozen=True)
class Ed25519SignatureBlock:
    """Ed25519 signature envelope with explicit SHA-256 public key fingerprint."""

    algorithm: str
    public_key_hex: str
    public_key_fingerprint_sha256: str
    signature_hex: str

    def validate_format(self) -> tuple[bytes, bytes]:
        if self.algorithm != ED25519_ALGORITHM:
            raise ReceiptVerificationError(
                "unsupported_signature_algorithm",
                f"signature.algorithm must be {ED25519_ALGORITHM!r}, got {self.algorithm!r}",
            )
        pub_bytes = _decode_lower_hex32(self.public_key_hex, "signature.public_key_hex")
        sig_bytes = _decode_lower_hex_exact(self.signature_hex, 64, "signature.signature_hex")
        recorded_fp = _decode_lower_hex32(
            self.public_key_fingerprint_sha256, "signature.public_key_fingerprint_sha256"
        )
        expected_fp = hashlib.sha256(pub_bytes).digest()
        if not _ct_eq_bytes(recorded_fp, expected_fp):
            raise ReceiptVerificationError(
                "public_key_fingerprint_mismatch",
                "signature.public_key_fingerprint_sha256 does not match SHA-256(public_key_hex)",
            )
        return pub_bytes, sig_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "public_key_fingerprint_sha256": self.public_key_fingerprint_sha256,
            "public_key_hex": self.public_key_hex,
            "signature_hex": self.signature_hex,
        }

    @classmethod
    def from_dict(cls, data: object) -> Ed25519SignatureBlock:
        if not isinstance(data, Mapping):
            raise ReceiptVerificationError("json_type_mismatch", "signature must be a JSON object")
        required = {
            "algorithm",
            "public_key_hex",
            "public_key_fingerprint_sha256",
            "signature_hex",
        }
        unknown = set(data.keys()) - required
        if unknown:
            raise ReceiptVerificationError(
                "unknown_json_field",
                f"signature: unknown field(s) {sorted(unknown)!r}",
            )
        for req in sorted(required):
            if req not in data:
                raise ReceiptVerificationError(
                    "missing_json_field",
                    f"signature: missing required field {req!r}",
                )
        for req in sorted(required):
            if not isinstance(data[req], str):
                raise ReceiptVerificationError(
                    "json_type_mismatch",
                    f"signature.{req}: expected string",
                )
        block = cls(
            algorithm=data["algorithm"],
            public_key_hex=data["public_key_hex"],
            public_key_fingerprint_sha256=data["public_key_fingerprint_sha256"],
            signature_hex=data["signature_hex"],
        )
        block.validate_format()
        return block


def _validate_lowering_flags(raw: object) -> tuple[tuple[str, FlagValue], ...]:
    if not isinstance(raw, Mapping):
        raise ReceiptVerificationError(
            "json_type_mismatch",
            "lowering_flags must be a JSON object",
        )
    pairs: list[tuple[str, FlagValue]] = []
    for k, v in sorted(raw.items()):
        if not isinstance(k, str) or not k.strip():
            raise ReceiptVerificationError(
                "invalid_lowering_flag",
                "lowering_flags keys must be non-empty strings",
            )
        if not isinstance(v, (str, bool, int)):
            raise ReceiptVerificationError(
                "json_type_mismatch",
                f"lowering_flags.{k}: expected string, integer, or boolean",
            )
        pairs.append((k, v))
    return tuple(pairs)


@dataclass(frozen=True)
class ProvenanceReceipt:
    """Signed compilation and benchmark provenance receipt (`xlaxiom.provenance-receipt.v1`)."""

    schema_version: str
    input_ir_sha256: str
    compiler_commit_sha: str
    hardware_profile_sha256: str
    lowering_flags: tuple[tuple[str, FlagValue], ...]
    epistemic_tier: EpistemicTier
    metrics: ProvenanceMetrics
    payload_sha256: str
    signature: Ed25519SignatureBlock

    def _unsigned_body_dict(self) -> dict[str, Any]:
        return {
            "compiler_commit_sha": self.compiler_commit_sha,
            "epistemic_tier": self.epistemic_tier.value,
            "hardware_profile_sha256": self.hardware_profile_sha256,
            "input_ir_sha256": self.input_ir_sha256,
            "lowering_flags": {k: v for k, v in self.lowering_flags},
            "metrics": self.metrics.to_dict(),
            "schema_version": self.schema_version,
        }

    def compute_payload_sha256_bytes(self) -> bytes:
        body_bytes = canonical_json_str(self._unsigned_body_dict()).encode("utf-8")
        return hashlib.sha256(PROVENANCE_RECEIPT_PAYLOAD_DOMAIN + body_bytes).digest()

    def signing_message(self) -> bytes:
        """Return `PROVENANCE_RECEIPT_ED25519_DOMAIN || payload_sha256_bytes`."""
        return PROVENANCE_RECEIPT_ED25519_DOMAIN + _decode_lower_hex32(
            self.payload_sha256, "receipt.payload_sha256"
        )

    def to_dict(self) -> dict[str, Any]:
        body = self._unsigned_body_dict()
        body["payload_sha256"] = self.payload_sha256
        body["signature"] = self.signature.to_dict()
        return body

    def to_canonical_json(self) -> str:
        return canonical_json_str(self.to_dict())

    @classmethod
    def build_and_sign(
        cls,
        *,
        input_ir_sha256: str,
        compiler_commit_sha: str,
        hardware_profile: HardwareProfileSnapshot | str,
        lowering_flags: Mapping[str, FlagValue],
        metrics: ProvenanceMetrics | Mapping[str, Any],
        epistemic_tier: EpistemicTier | str | None = None,
        private_key_pem: str | Path,
    ) -> ProvenanceReceipt:
        """Construct, hash, and sign a `ProvenanceReceipt` with an Ed25519 PEM private key."""
        _decode_lower_hex32(input_ir_sha256, "input_ir_sha256")
        _validate_git_commit_sha(compiler_commit_sha, "compiler_commit_sha")

        if isinstance(hardware_profile, HardwareProfileSnapshot):
            hardware_profile.verify()
            hw_sha = hardware_profile.snapshot_sha256
            tier = hardware_profile.epistemic_tier
            if epistemic_tier is not None:
                explicit_tier = (
                    epistemic_tier
                    if isinstance(epistemic_tier, EpistemicTier)
                    else EpistemicTier(epistemic_tier)
                )
                if explicit_tier is not tier:
                    raise ReceiptVerificationError(
                        "epistemic_tier_mismatch",
                        f"receipt epistemic_tier {explicit_tier.value!r} does not match "
                        f"hardware profile tier {tier.value!r}",
                    )
        else:
            hw_sha = _decode_lower_hex32(hardware_profile, "hardware_profile_sha256").hex()
            if epistemic_tier is None:
                raise ReceiptVerificationError(
                    "missing_epistemic_tier",
                    "epistemic_tier is required when hardware_profile is passed as a digest",
                )
            try:
                tier = (
                    epistemic_tier
                    if isinstance(epistemic_tier, EpistemicTier)
                    else EpistemicTier(epistemic_tier)
                )
            except ValueError as exc:
                raise ReceiptVerificationError(
                    "invalid_epistemic_tier",
                    f"invalid epistemic_tier {epistemic_tier!r}",
                ) from exc

        validated_flags = _validate_lowering_flags(lowering_flags)
        validated_metrics = (
            metrics
            if isinstance(metrics, ProvenanceMetrics)
            else ProvenanceMetrics.from_dict(metrics)
        )
        validated_metrics.validate()

        unsigned_body = {
            "compiler_commit_sha": compiler_commit_sha,
            "epistemic_tier": tier.value,
            "hardware_profile_sha256": hw_sha,
            "input_ir_sha256": input_ir_sha256,
            "lowering_flags": {k: v for k, v in validated_flags},
            "metrics": validated_metrics.to_dict(),
            "schema_version": PROVENANCE_RECEIPT_SCHEMA_VERSION,
        }
        payload_digest_bytes = hashlib.sha256(
            PROVENANCE_RECEIPT_PAYLOAD_DOMAIN + canonical_json_str(unsigned_body).encode("utf-8")
        ).digest()
        payload_sha256 = payload_digest_bytes.hex()
        signing_msg = PROVENANCE_RECEIPT_ED25519_DOMAIN + payload_digest_bytes

        pub_hex, sig_hex = sign_ed25519_with_openssl(signing_msg, private_key_pem)
        pubkey_fp = compute_public_key_fingerprint_sha256(pub_hex)
        sig_block = Ed25519SignatureBlock(
            algorithm=ED25519_ALGORITHM,
            public_key_hex=pub_hex,
            public_key_fingerprint_sha256=pubkey_fp,
            signature_hex=sig_hex,
        )
        receipt = cls(
            schema_version=PROVENANCE_RECEIPT_SCHEMA_VERSION,
            input_ir_sha256=input_ir_sha256,
            compiler_commit_sha=compiler_commit_sha,
            hardware_profile_sha256=hw_sha,
            lowering_flags=validated_flags,
            epistemic_tier=tier,
            metrics=validated_metrics,
            payload_sha256=payload_sha256,
            signature=sig_block,
        )
        receipt.verify()
        return receipt

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProvenanceReceipt:
        if not isinstance(data, Mapping):
            raise ReceiptVerificationError("json_type_mismatch", "receipt must be a JSON object")
        required = {
            "schema_version",
            "input_ir_sha256",
            "compiler_commit_sha",
            "hardware_profile_sha256",
            "lowering_flags",
            "epistemic_tier",
            "metrics",
            "payload_sha256",
            "signature",
        }
        unknown = set(data.keys()) - required
        if unknown:
            raise ReceiptVerificationError(
                "unknown_json_field",
                f"receipt: unknown field(s) {sorted(unknown)!r}",
            )
        for req in sorted(required):
            if req not in data:
                raise ReceiptVerificationError(
                    "missing_json_field",
                    f"receipt: missing required field {req!r}",
                )

        schema_version = data["schema_version"]
        if not isinstance(schema_version, str):
            raise ReceiptVerificationError(
                "json_type_mismatch", "receipt.schema_version must be a string"
            )
        input_ir_sha256 = data["input_ir_sha256"]
        compiler_commit_sha = data["compiler_commit_sha"]
        hardware_profile_sha256 = data["hardware_profile_sha256"]
        payload_sha256 = data["payload_sha256"]
        raw_tier = data["epistemic_tier"]
        for fname, fval in (
            ("input_ir_sha256", input_ir_sha256),
            ("compiler_commit_sha", compiler_commit_sha),
            ("hardware_profile_sha256", hardware_profile_sha256),
            ("payload_sha256", payload_sha256),
            ("epistemic_tier", raw_tier),
        ):
            if not isinstance(fval, str):
                raise ReceiptVerificationError(
                    "json_type_mismatch", f"receipt.{fname} must be a string"
                )

        _decode_lower_hex32(input_ir_sha256, "receipt.input_ir_sha256")
        _validate_git_commit_sha(compiler_commit_sha, "receipt.compiler_commit_sha")
        _decode_lower_hex32(hardware_profile_sha256, "receipt.hardware_profile_sha256")
        _decode_lower_hex32(payload_sha256, "receipt.payload_sha256")

        try:
            tier = EpistemicTier(raw_tier)
        except ValueError as exc:
            raise ReceiptVerificationError(
                "invalid_epistemic_tier",
                f"receipt.epistemic_tier: invalid value {raw_tier!r}",
            ) from exc

        return cls(
            schema_version=schema_version,
            input_ir_sha256=input_ir_sha256,
            compiler_commit_sha=compiler_commit_sha,
            hardware_profile_sha256=hardware_profile_sha256,
            lowering_flags=_validate_lowering_flags(data["lowering_flags"]),
            epistemic_tier=tier,
            metrics=ProvenanceMetrics.from_dict(data["metrics"]),
            payload_sha256=payload_sha256,
            signature=Ed25519SignatureBlock.from_dict(data["signature"]),
        )

    def verify(
        self,
        *,
        expected_input_ir_sha256: str | None = None,
        expected_hardware_profile: HardwareProfileSnapshot | None = None,
        expected_public_key_fingerprint_sha256: str | None = None,
        expected_epistemic_tier: EpistemicTier | None = None,
        ed25519_verifier: Ed25519Verifier | None = None,
    ) -> None:
        """Fail-closed verification of schema, hashes, signature, and optional bindings."""
        if self.schema_version != PROVENANCE_RECEIPT_SCHEMA_VERSION:
            raise ReceiptVerificationError(
                "schema_version_mismatch",
                f"expected schema_version {PROVENANCE_RECEIPT_SCHEMA_VERSION!r}, "
                f"got {self.schema_version!r}",
            )
        _decode_lower_hex32(self.input_ir_sha256, "receipt.input_ir_sha256")
        _validate_git_commit_sha(self.compiler_commit_sha, "receipt.compiler_commit_sha")
        _decode_lower_hex32(self.hardware_profile_sha256, "receipt.hardware_profile_sha256")
        self.metrics.validate()
        pub_bytes, sig_bytes = self.signature.validate_format()

        recorded_payload = _decode_lower_hex32(self.payload_sha256, "receipt.payload_sha256")
        computed_payload = self.compute_payload_sha256_bytes()
        if not _ct_eq_bytes(recorded_payload, computed_payload):
            raise ReceiptVerificationError(
                "payload_hash_mismatch",
                "receipt.payload_sha256 does not match recomputed canonical payload digest",
            )

        if expected_input_ir_sha256 is not None:
            exp_ir = _decode_lower_hex32(expected_input_ir_sha256, "expected_input_ir_sha256")
            if not _ct_eq_bytes(
                _decode_lower_hex32(self.input_ir_sha256, "receipt.input_ir_sha256"), exp_ir
            ):
                raise ReceiptVerificationError(
                    "input_ir_hash_mismatch",
                    "receipt.input_ir_sha256 does not match expected input IR hash",
                )

        if expected_hardware_profile is not None:
            expected_hardware_profile.verify()
            if not hmac.compare_digest(
                self.hardware_profile_sha256, expected_hardware_profile.snapshot_sha256
            ):
                raise ReceiptVerificationError(
                    "hardware_profile_hash_mismatch",
                    "receipt.hardware_profile_sha256 does not match hardware profile snapshot",
                )
            if self.epistemic_tier is not expected_hardware_profile.epistemic_tier:
                raise ReceiptVerificationError(
                    "epistemic_tier_mismatch",
                    f"receipt epistemic_tier {self.epistemic_tier.value!r} != "
                    f"hardware profile tier {expected_hardware_profile.epistemic_tier.value!r}",
                )

        if (
            expected_epistemic_tier is not None
            and self.epistemic_tier is not expected_epistemic_tier
        ):
            raise ReceiptVerificationError(
                "epistemic_tier_mismatch",
                f"expected epistemic_tier {expected_epistemic_tier.value!r}, "
                f"got {self.epistemic_tier.value!r}",
            )

        if expected_public_key_fingerprint_sha256 is not None:
            exp_fp = _decode_lower_hex32(
                expected_public_key_fingerprint_sha256,
                "expected_public_key_fingerprint_sha256",
            )
            rec_fp = _decode_lower_hex32(
                self.signature.public_key_fingerprint_sha256,
                "signature.public_key_fingerprint_sha256",
            )
            if not _ct_eq_bytes(rec_fp, exp_fp):
                raise ReceiptVerificationError(
                    "public_key_fingerprint_mismatch",
                    "receipt public_key_fingerprint_sha256 does not match pinned fingerprint",
                )

        verify_fn = ed25519_verifier or _ed25519_verify_via_openssl
        if not verify_fn(pub_bytes, self.signing_message(), sig_bytes):
            raise ReceiptVerificationError(
                "ed25519_signature_mismatch",
                "Ed25519 signature verification failed",
            )


def verify_provenance_receipt_json(
    raw: str | bytes,
    *,
    strict_canonical: bool = True,
    expected_input_ir_sha256: str | None = None,
    expected_hardware_profile: HardwareProfileSnapshot | None = None,
    expected_public_key_fingerprint_sha256: str | None = None,
    expected_epistemic_tier: EpistemicTier | None = None,
    ed25519_verifier: Ed25519Verifier | None = None,
) -> ProvenanceReceipt:
    """Parse and cryptographically verify a serialized `xlaxiom.provenance-receipt.v1` JSON."""
    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
    try:
        parsed = parse_strict_json_object(raw_bytes, context="ProvenanceReceipt")
    except HardwareProfileError as exc:
        raise ReceiptVerificationError(exc.code, str(exc)) from exc

    receipt = ProvenanceReceipt.from_dict(parsed)

    if strict_canonical:
        canonical_bytes = receipt.to_canonical_json().encode("utf-8")
        if raw_bytes != canonical_bytes:
            raise ReceiptVerificationError(
                "non_canonical_receipt_bytes",
                "receipt bytes are not in exact canonical JSON form (possible tampering)",
            )

    receipt.verify(
        expected_input_ir_sha256=expected_input_ir_sha256,
        expected_hardware_profile=expected_hardware_profile,
        expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
        expected_epistemic_tier=expected_epistemic_tier,
        ed25519_verifier=ed25519_verifier,
    )
    return receipt


def load_and_verify_provenance_receipt(
    path: str | Path,
    *,
    strict_canonical: bool = True,
    expected_input_ir_sha256: str | None = None,
    expected_hardware_profile: HardwareProfileSnapshot | None = None,
    expected_public_key_fingerprint_sha256: str | None = None,
    expected_epistemic_tier: EpistemicTier | None = None,
    ed25519_verifier: Ed25519Verifier | None = None,
) -> ProvenanceReceipt:
    """Read and fail-closed verify a provenance receipt file from disk."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ReceiptVerificationError("io_error", f"cannot read receipt file: {exc}") from exc
    return verify_provenance_receipt_json(
        raw,
        strict_canonical=strict_canonical,
        expected_input_ir_sha256=expected_input_ir_sha256,
        expected_hardware_profile=expected_hardware_profile,
        expected_public_key_fingerprint_sha256=expected_public_key_fingerprint_sha256,
        expected_epistemic_tier=expected_epistemic_tier,
        ed25519_verifier=ed25519_verifier,
    )


def build_verifier_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xlaxiom-verify-receipt",
        description=(
            "Standalone fail-closed verifier for signed xlaxiom.provenance-receipt.v1 receipts."
        ),
    )
    parser.add_argument("--receipt", required=True, help="Path to provenance receipt JSON file.")
    parser.add_argument(
        "--hardware-profile",
        default=None,
        help="Optional hardware auto-profiler snapshot JSON to verify and cross-check.",
    )
    parser.add_argument(
        "--input-ir",
        default=None,
        help="Optional input IR/graph file whose SHA-256 must match input_ir_sha256.",
    )
    parser.add_argument(
        "--expected-pubkey-fingerprint",
        default=None,
        help="Optional pinned 64-hex SHA-256 Ed25519 public key fingerprint.",
    )
    parser.add_argument(
        "--expected-tier",
        choices=tuple(t.value for t in EpistemicTier),
        default=None,
        help="Optional required epistemic tier.",
    )
    parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Allow non-canonical JSON formatting while keeping all schema/hash/sig checks strict.",
    )
    return parser


def run_verifier_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the standalone provenance receipt verifier CLI."""
    args = build_verifier_arg_parser().parse_args(argv)

    hw_profile: HardwareProfileSnapshot | None = None
    if args.hardware_profile:
        try:
            hw_profile = load_hardware_profile(args.hardware_profile)
        except HardwareProfileError as exc:
            print(
                json.dumps(
                    {"status": "rejected", "error_code": exc.code, "error": str(exc)},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 2

    expected_ir_sha: str | None = None
    if args.input_ir:
        try:
            expected_ir_sha = hashlib.sha256(Path(args.input_ir).read_bytes()).hexdigest()
        except OSError as exc:
            print(
                json.dumps(
                    {"status": "rejected", "error_code": "io_error", "error": str(exc)},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 2

    expected_tier = EpistemicTier(args.expected_tier) if args.expected_tier else None

    try:
        receipt = load_and_verify_provenance_receipt(
            args.receipt,
            strict_canonical=not args.non_strict,
            expected_input_ir_sha256=expected_ir_sha,
            expected_hardware_profile=hw_profile,
            expected_public_key_fingerprint_sha256=args.expected_pubkey_fingerprint,
            expected_epistemic_tier=expected_tier,
        )
    except (ReceiptVerificationError, HardwareProfileError) as exc:
        print(
            json.dumps(
                {"status": "rejected", "error_code": exc.code, "error": str(exc)},
                indent=2,
                sort_keys=True,
            )
        )
        return 2

    print(
        json.dumps(
            {
                "status": "verified",
                "schema_version": receipt.schema_version,
                "payload_sha256": receipt.payload_sha256,
                "input_ir_sha256": receipt.input_ir_sha256,
                "compiler_commit_sha": receipt.compiler_commit_sha,
                "hardware_profile_sha256": receipt.hardware_profile_sha256,
                "epistemic_tier": receipt.epistemic_tier.value,
                "public_key_fingerprint_sha256": receipt.signature.public_key_fingerprint_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_verifier_cli())
