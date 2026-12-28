# SPDX-License-Identifier: Apache-2.0
"""Fail-closed hardware-ceiling auto-profiler with strict epistemic tiering.

Emits deterministic, sanitized JSON snapshots before any kernel or lowering benchmark.
Never guesses missing hardware capabilities or unknown alignment constraints, never blurs
epistemic tiers (T1 host/mock vs. T2 simulator vs. T3 measured silicon), and never emits
raw serials, host secrets, real UUIDs, or PCI BDFs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .hardware import enumerate_physical_gpus, environment_manifest

HARDWARE_PROFILE_SCHEMA_VERSION = "xlaxiom.hardware-profile.v1"
HARDWARE_PROFILE_DOMAIN = b"xlaxiom.hardware-profile.v1\x00"
DEVICE_FINGERPRINT_DOMAIN = "xlaxiom.device-fingerprint.v1"

VALID_BACKENDS: frozenset[str] = frozenset(
    {"cpu", "cuda", "rocm", "tpu", "metal", "simulator", "mock"}
)
VALID_PROFILE_DTYPES: frozenset[str] = frozenset(
    {
        "fp4_e2m1",
        "fp8_e4m3",
        "fp8_e5m2",
        "fp16",
        "bf16",
        "fp32",
        "fp64",
        "int8",
        "int16",
        "int32",
        "int64",
    }
)

_FORBIDDEN_KEY_NAMES: frozenset[str] = frozenset(
    {
        "serial",
        "serial_number",
        "board_serial",
        "uuid",
        "raw_uuid",
        "gpu_uuid",
        "device_uuid",
        "pci_bdf",
        "pci_bus_id",
        "bus_id",
        "secret",
        "host_secret",
        "api_key",
        "token",
        "password",
        "private_key",
        "hostname",
    }
)

_RAW_UUID_RE = re.compile(
    r"(?:GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_PCI_BDF_RE = re.compile(r"\b(?:[0-9a-fA-F]{4}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
_PEM_RE = re.compile("-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
_SECRET_VALUE_RE = re.compile(
    r"\b(?:"
    + "AKIA"
    + r"[A-Za-z0-9]{16}|(?:gh"
    + r"p|gh"
    + r"o)_[A-Za-z0-9]{20,}|github_"
    + r"pat_[A-Za-z0-9_]{20,}|sk"
    + r"-[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._~+/=-]{16,})\b",
    re.IGNORECASE,
)


class EpistemicTier(StrEnum):
    """Strict epistemic classification separating mock, simulated, and measured silicon runs."""

    T1_HOST_MOCK = "T1_HOST_MOCK"
    T2_SIMULATOR = "T2_SIMULATOR"
    T3_MEASURED_SILICON = "T3_MEASURED_SILICON"


class HardwareProfileError(ValueError):
    """Fail-closed error raised when hardware capabilities, alignment, or sanitization fail."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _normalize_float(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _normalize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HardwareProfileError(
                "non_finite_number",
                "non-finite floating-point value (NaN/Infinity) is forbidden",
            )
        return _normalize_float(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _normalize_json_value(v) for k, v in sorted(value.items())}
    raise HardwareProfileError(
        "unsupported_json_type",
        f"unsupported value type for canonical JSON: {type(value).__name__}",
    )


def canonical_json_str(payload: Mapping[str, Any]) -> str:
    """Serialize a mapping into deterministic compact sorted-key JSON."""
    normalized = _normalize_json_value(payload)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )


def parse_strict_json_object(raw: str | bytes, *, context: str = "JSON") -> dict[str, Any]:
    """Parse JSON strictly, rejecting duplicate keys, NaN/Infinity, and non-object roots."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HardwareProfileError("invalid_utf8", f"{context}: invalid UTF-8: {exc}") from exc
    else:
        text = raw

    def _reject_constant(token: str) -> Any:
        raise HardwareProfileError(
            "non_finite_number",
            f"{context}: non-finite JSON constant {token!r} is forbidden",
        )

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise HardwareProfileError(
                    "duplicate_json_key",
                    f"{context}: duplicate JSON key {key!r}",
                )
            obj[key] = val
        return obj

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except HardwareProfileError:
        raise
    except json.JSONDecodeError as exc:
        raise HardwareProfileError(
            "invalid_json",
            f"{context}: malformed JSON: {exc}",
        ) from exc

    if not isinstance(parsed, dict):
        raise HardwareProfileError("json_type_mismatch", f"{context}: root must be a JSON object")
    return parsed


def sanitize_device_fingerprint(raw_device_identity: str, *, salt: str | None = None) -> str:
    """Return a deterministic 64-hex SHA-256 fingerprint without retaining raw identifiers."""
    if not isinstance(raw_device_identity, str) or not raw_device_identity.strip():
        raise HardwareProfileError(
            "missing_device_identity",
            "raw_device_identity must be a non-empty string to compute device fingerprint",
        )
    effective_salt = (
        salt
        if salt is not None
        else os.environ.get("XLAXIOM_DEVICE_SALT", "xlaxiom-hardware-profiler")
    )
    material = f"{DEVICE_FINGERPRINT_DOMAIN}:{effective_salt}:{raw_device_identity}".encode()
    return hashlib.sha256(material).hexdigest()


def _validate_sha256_hex(raw: object, field: str) -> str:
    if not isinstance(raw, str) or len(raw) != 64:
        raise HardwareProfileError(
            "invalid_sha256",
            f"{field}: expected 64 lowercase hex characters",
        )
    if any(not ("0" <= ch <= "9" or "a" <= ch <= "f") for ch in raw):
        raise HardwareProfileError(
            "invalid_sha256",
            f"{field}: contains non-lowercase-hex characters",
        )
    return raw


def _scan_for_sensitive_identifiers(value: Any, path: str = "snapshot") -> None:
    """Fail closed if raw UUIDs, PCI BDFs, serial keys, or host secrets appear anywhere."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in _FORBIDDEN_KEY_NAMES:
                raise HardwareProfileError(
                    "sensitive_field_forbidden",
                    f"{path}.{key_str}: raw hardware/secret field name is forbidden in snapshots",
                )
            _scan_for_sensitive_identifiers(item, f"{path}.{key_str}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _scan_for_sensitive_identifiers(item, f"{path}[{idx}]")
        return
    if isinstance(value, str):
        if _RAW_UUID_RE.search(value):
            raise HardwareProfileError(
                "sensitive_identifier_detected",
                f"{path}: raw UUID detected; store sanitized SHA-256 device fingerprint instead",
            )
        if _PCI_BDF_RE.search(value):
            raise HardwareProfileError(
                "sensitive_identifier_detected",
                f"{path}: raw PCI BDF detected; omit raw bus topology from portable snapshots",
            )
        if _PEM_RE.search(value) or _SECRET_VALUE_RE.search(value):
            raise HardwareProfileError(
                "sensitive_identifier_detected",
                f"{path}: host secret or private key material detected in snapshot",
            )


def _require_positive_finite_float(raw: object, field: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise HardwareProfileError(
            "missing_required_capability",
            f"{field}: required positive finite number is missing or invalid",
        )
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise HardwareProfileError(
            "invalid_capability_value",
            f"{field}: must be finite and > 0 (got {raw!r})",
        )
    return _normalize_float(val)


def _require_positive_int(raw: object, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise HardwareProfileError(
            "missing_required_capability",
            f"{field}: required positive integer is missing or invalid",
        )
    if raw <= 0:
        raise HardwareProfileError(
            "invalid_capability_value",
            f"{field}: must be > 0 (got {raw!r})",
        )
    return raw


def _require_alignment_bytes(raw: object, field: str = "ceilings.alignment_bytes") -> int:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, int):
        raise HardwareProfileError(
            "unknown_alignment_constraint",
            f"{field}: alignment constraint is missing or unknown; refusing to guess defaults",
        )
    if raw <= 0 or (raw & (raw - 1)) != 0:
        raise HardwareProfileError(
            "invalid_alignment_constraint",
            f"{field}: alignment must be a positive power of two (got {raw!r})",
        )
    return raw


def _require_supported_dtypes(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise HardwareProfileError(
            "missing_required_capability",
            "ceilings.supported_dtypes: must be a non-empty list of supported dtypes",
        )
    normalized: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or item not in VALID_PROFILE_DTYPES:
            raise HardwareProfileError(
                "invalid_capability_value",
                f"ceilings.supported_dtypes[{idx}]: unsupported dtype {item!r}",
            )
        normalized.append(item)
    return tuple(sorted(set(normalized)))


@dataclass(frozen=True)
class HardwareCeilings:
    """Explicit compute, SRAM, VRAM, bandwidth, and alignment ceilings."""

    peak_compute_gflops: float
    sram_bytes: int
    vram_bytes: int
    memory_bandwidth_gbs: float
    alignment_bytes: int
    supported_dtypes: tuple[str, ...]

    def validate(self) -> None:
        _require_positive_finite_float(self.peak_compute_gflops, "ceilings.peak_compute_gflops")
        _require_positive_int(self.sram_bytes, "ceilings.sram_bytes")
        _require_positive_int(self.vram_bytes, "ceilings.vram_bytes")
        _require_positive_finite_float(self.memory_bandwidth_gbs, "ceilings.memory_bandwidth_gbs")
        _require_alignment_bytes(self.alignment_bytes, "ceilings.alignment_bytes")
        _require_supported_dtypes(self.supported_dtypes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment_bytes": self.alignment_bytes,
            "memory_bandwidth_gbs": _normalize_float(self.memory_bandwidth_gbs),
            "peak_compute_gflops": _normalize_float(self.peak_compute_gflops),
            "sram_bytes": self.sram_bytes,
            "supported_dtypes": sorted(set(self.supported_dtypes)),
            "vram_bytes": self.vram_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HardwareCeilings:
        if not isinstance(data, Mapping):
            raise HardwareProfileError("json_type_mismatch", "ceilings must be an object")
        expected_keys = {
            "peak_compute_gflops",
            "sram_bytes",
            "vram_bytes",
            "memory_bandwidth_gbs",
            "alignment_bytes",
            "supported_dtypes",
        }
        unknown = set(data.keys()) - expected_keys
        if unknown:
            raise HardwareProfileError(
                "unknown_schema_field",
                f"ceilings: unknown field(s) {sorted(unknown)!r}",
            )
        if "alignment_bytes" not in data:
            raise HardwareProfileError(
                "unknown_alignment_constraint",
                "ceilings.alignment_bytes is required; refusing to guess alignment defaults",
            )
        for req in sorted(expected_keys):
            if req not in data:
                raise HardwareProfileError(
                    "missing_required_capability",
                    f"ceilings.{req} is required; refusing to guess capability defaults",
                )
        ceilings = cls(
            peak_compute_gflops=_require_positive_finite_float(
                data["peak_compute_gflops"], "ceilings.peak_compute_gflops"
            ),
            sram_bytes=_require_positive_int(data["sram_bytes"], "ceilings.sram_bytes"),
            vram_bytes=_require_positive_int(data["vram_bytes"], "ceilings.vram_bytes"),
            memory_bandwidth_gbs=_require_positive_finite_float(
                data["memory_bandwidth_gbs"], "ceilings.memory_bandwidth_gbs"
            ),
            alignment_bytes=_require_alignment_bytes(
                data["alignment_bytes"], "ceilings.alignment_bytes"
            ),
            supported_dtypes=_require_supported_dtypes(data["supported_dtypes"]),
        )
        ceilings.validate()
        return ceilings


def _validate_epistemic_consistency(
    *,
    backend: str,
    device_class: str,
    epistemic_tier: EpistemicTier,
    driver_runtime_versions: Mapping[str, str],
) -> None:
    """Prevent blurring between T1 host/mock, T2 simulator, and T3 measured silicon."""
    lower_class = device_class.lower()
    if backend == "mock" and epistemic_tier is not EpistemicTier.T1_HOST_MOCK:
        raise HardwareProfileError(
            "epistemic_tier_violation",
            f"mock backend must use {EpistemicTier.T1_HOST_MOCK.value}, got {epistemic_tier.value}",
        )
    if backend == "simulator" and epistemic_tier is not EpistemicTier.T2_SIMULATOR:
        raise HardwareProfileError(
            "epistemic_tier_violation",
            f"simulator backend must use {EpistemicTier.T2_SIMULATOR.value}, "
            f"got {epistemic_tier.value}",
        )
    if epistemic_tier is EpistemicTier.T3_MEASURED_SILICON:
        if backend in {"mock", "simulator"} or "mock" in lower_class or "sim" in lower_class:
            raise HardwareProfileError(
                "epistemic_tier_violation",
                "non-silicon/mock/simulator backend cannot claim T3_MEASURED_SILICON",
            )
        driver_ver = driver_runtime_versions.get("driver", "").strip().lower()
        runtime_ver = driver_runtime_versions.get("runtime", "").strip().lower()
        invalid_markers = {"", "none", "unknown", "mock", "simulated", "n/a"}
        if driver_ver in invalid_markers or runtime_ver in invalid_markers:
            raise HardwareProfileError(
                "epistemic_tier_violation",
                "T3_MEASURED_SILICON requires concrete non-mock driver and runtime versions",
            )


def _validate_versions(raw: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, Mapping) or not raw:
        raise HardwareProfileError(
            "missing_required_capability",
            "driver_runtime_versions must be a non-empty object of version strings",
        )
    pairs: list[tuple[str, str]] = []
    for k, v in sorted(raw.items()):
        if not isinstance(k, str) or not k.strip():
            raise HardwareProfileError(
                "invalid_version_metadata",
                "driver_runtime_versions keys must be non-empty strings",
            )
        if not isinstance(v, str) or not v.strip():
            raise HardwareProfileError(
                "invalid_version_metadata",
                f"driver_runtime_versions.{k} must be a non-empty string",
            )
        pairs.append((k, v))
    keys = {k for k, _ in pairs}
    if "runtime" not in keys or "driver" not in keys:
        raise HardwareProfileError(
            "missing_required_capability",
            "driver_runtime_versions must include at least 'driver' and 'runtime' entries",
        )
    return tuple(pairs)


@dataclass(frozen=True)
class HardwareProfileSnapshot:
    """Deterministic, sanitized, content-addressed hardware auto-profiler snapshot."""

    schema_version: str
    backend: str
    device_class: str
    epistemic_tier: EpistemicTier
    ceilings: HardwareCeilings
    driver_runtime_versions: tuple[tuple[str, str], ...]
    device_fingerprint_sha256: str
    snapshot_sha256: str

    def _body_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "ceilings": self.ceilings.to_dict(),
            "device_class": self.device_class,
            "device_fingerprint_sha256": self.device_fingerprint_sha256,
            "driver_runtime_versions": {k: v for k, v in self.driver_runtime_versions},
            "epistemic_tier": self.epistemic_tier.value,
            "schema_version": self.schema_version,
        }

    def compute_snapshot_sha256(self) -> str:
        body_bytes = canonical_json_str(self._body_dict()).encode("utf-8")
        return hashlib.sha256(HARDWARE_PROFILE_DOMAIN + body_bytes).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        body = self._body_dict()
        body["snapshot_sha256"] = self.snapshot_sha256
        return body

    def to_canonical_json(self) -> str:
        return canonical_json_str(self.to_dict())

    def verify(self) -> None:
        if self.schema_version != HARDWARE_PROFILE_SCHEMA_VERSION:
            raise HardwareProfileError(
                "schema_version_mismatch",
                f"expected schema_version {HARDWARE_PROFILE_SCHEMA_VERSION!r}, "
                f"got {self.schema_version!r}",
            )
        if self.backend not in VALID_BACKENDS:
            raise HardwareProfileError(
                "invalid_backend",
                f"unsupported backend {self.backend!r}; expected one of {sorted(VALID_BACKENDS)}",
            )
        if not self.device_class or not self.device_class.strip():
            raise HardwareProfileError(
                "missing_required_capability",
                "device_class must be a non-empty string",
            )
        self.ceilings.validate()
        versions_dict = dict(_validate_versions(dict(self.driver_runtime_versions)))
        _validate_epistemic_consistency(
            backend=self.backend,
            device_class=self.device_class,
            epistemic_tier=self.epistemic_tier,
            driver_runtime_versions=versions_dict,
        )
        _validate_sha256_hex(self.device_fingerprint_sha256, "device_fingerprint_sha256")
        _validate_sha256_hex(self.snapshot_sha256, "snapshot_sha256")
        _scan_for_sensitive_identifiers(self.to_dict())
        expected = self.compute_snapshot_sha256()
        if not hmac.compare_digest(self.snapshot_sha256, expected):
            raise HardwareProfileError(
                "snapshot_digest_mismatch",
                "snapshot_sha256 does not match canonical hardware profile body",
            )

    @classmethod
    def build(
        cls,
        *,
        backend: str,
        device_class: str,
        epistemic_tier: EpistemicTier | str,
        ceilings: HardwareCeilings | Mapping[str, Any],
        driver_runtime_versions: Mapping[str, str],
        raw_device_identity: str | None = None,
        device_fingerprint_sha256: str | None = None,
        fingerprint_salt: str | None = None,
    ) -> HardwareProfileSnapshot:
        """Build, validate, sanitize, and seal a deterministic hardware profile snapshot."""
        if not isinstance(backend, str) or backend.strip().lower() not in VALID_BACKENDS:
            raise HardwareProfileError(
                "invalid_backend",
                f"unsupported or missing backend {backend!r}",
            )
        norm_backend = backend.strip().lower()
        if not isinstance(device_class, str) or not device_class.strip():
            raise HardwareProfileError(
                "missing_required_capability",
                "device_class is required",
            )
        try:
            tier = (
                epistemic_tier
                if isinstance(epistemic_tier, EpistemicTier)
                else EpistemicTier(epistemic_tier)
            )
        except ValueError as exc:
            raise HardwareProfileError(
                "invalid_epistemic_tier",
                f"epistemic_tier must be one of {[t.value for t in EpistemicTier]}, "
                f"got {epistemic_tier!r}",
            ) from exc

        validated_ceilings = (
            HardwareCeilings(
                peak_compute_gflops=_require_positive_finite_float(
                    ceilings.peak_compute_gflops, "ceilings.peak_compute_gflops"
                ),
                sram_bytes=_require_positive_int(ceilings.sram_bytes, "ceilings.sram_bytes"),
                vram_bytes=_require_positive_int(ceilings.vram_bytes, "ceilings.vram_bytes"),
                memory_bandwidth_gbs=_require_positive_finite_float(
                    ceilings.memory_bandwidth_gbs, "ceilings.memory_bandwidth_gbs"
                ),
                alignment_bytes=_require_alignment_bytes(
                    ceilings.alignment_bytes, "ceilings.alignment_bytes"
                ),
                supported_dtypes=_require_supported_dtypes(ceilings.supported_dtypes),
            )
            if isinstance(ceilings, HardwareCeilings)
            else HardwareCeilings.from_dict(ceilings)
        )
        validated_ceilings.validate()
        version_pairs = _validate_versions(driver_runtime_versions)
        _validate_epistemic_consistency(
            backend=norm_backend,
            device_class=device_class.strip(),
            epistemic_tier=tier,
            driver_runtime_versions=dict(version_pairs),
        )

        if device_fingerprint_sha256 is not None:
            fp = _validate_sha256_hex(device_fingerprint_sha256, "device_fingerprint_sha256")
        elif raw_device_identity is not None:
            fp = sanitize_device_fingerprint(raw_device_identity, salt=fingerprint_salt)
        else:
            raise HardwareProfileError(
                "missing_device_identity",
                "either raw_device_identity or device_fingerprint_sha256 must be provided",
            )

        draft = cls(
            schema_version=HARDWARE_PROFILE_SCHEMA_VERSION,
            backend=norm_backend,
            device_class=device_class.strip(),
            epistemic_tier=tier,
            ceilings=validated_ceilings,
            driver_runtime_versions=version_pairs,
            device_fingerprint_sha256=fp,
            snapshot_sha256="0" * 64,
        )
        _scan_for_sensitive_identifiers(draft._body_dict())
        digest = draft.compute_snapshot_sha256()
        sealed = cls(
            schema_version=draft.schema_version,
            backend=draft.backend,
            device_class=draft.device_class,
            epistemic_tier=draft.epistemic_tier,
            ceilings=draft.ceilings,
            driver_runtime_versions=draft.driver_runtime_versions,
            device_fingerprint_sha256=draft.device_fingerprint_sha256,
            snapshot_sha256=digest,
        )
        sealed.verify()
        return sealed

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HardwareProfileSnapshot:
        if not isinstance(data, Mapping):
            raise HardwareProfileError("json_type_mismatch", "snapshot must be a JSON object")
        _scan_for_sensitive_identifiers(data)
        expected_keys = {
            "schema_version",
            "backend",
            "device_class",
            "epistemic_tier",
            "ceilings",
            "driver_runtime_versions",
            "device_fingerprint_sha256",
            "snapshot_sha256",
        }
        unknown = set(data.keys()) - expected_keys
        if unknown:
            raise HardwareProfileError(
                "unknown_schema_field",
                f"snapshot: unknown field(s) {sorted(unknown)!r}",
            )
        for req in sorted(expected_keys):
            if req not in data:
                raise HardwareProfileError(
                    "missing_schema_field",
                    f"snapshot: missing required field {req!r}",
                )
        raw_tier = data["epistemic_tier"]
        if not isinstance(raw_tier, str):
            raise HardwareProfileError("json_type_mismatch", "epistemic_tier must be a string")
        try:
            tier = EpistemicTier(raw_tier)
        except ValueError as exc:
            raise HardwareProfileError(
                "invalid_epistemic_tier",
                f"invalid epistemic_tier {raw_tier!r}",
            ) from exc

        raw_backend = data["backend"]
        raw_class = data["device_class"]
        raw_schema = data["schema_version"]
        if (
            not isinstance(raw_backend, str)
            or not isinstance(raw_class, str)
            or not isinstance(raw_schema, str)
        ):
            raise HardwareProfileError("json_type_mismatch", "string metadata field type mismatch")

        raw_ceilings = data["ceilings"]
        if not isinstance(raw_ceilings, Mapping):
            raise HardwareProfileError("json_type_mismatch", "ceilings must be an object")

        snapshot = cls(
            schema_version=raw_schema,
            backend=raw_backend,
            device_class=raw_class,
            epistemic_tier=tier,
            ceilings=HardwareCeilings.from_dict(raw_ceilings),
            driver_runtime_versions=_validate_versions(data["driver_runtime_versions"]),
            device_fingerprint_sha256=_validate_sha256_hex(
                data["device_fingerprint_sha256"], "device_fingerprint_sha256"
            ),
            snapshot_sha256=_validate_sha256_hex(data["snapshot_sha256"], "snapshot_sha256"),
        )
        snapshot.verify()
        return snapshot

    @classmethod
    def from_json(cls, raw: str | bytes) -> HardwareProfileSnapshot:
        return cls.from_dict(parse_strict_json_object(raw, context="HardwareProfileSnapshot"))


def probe_sanitized_host_versions(*, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Collect sanitized runtime/driver version strings with zero hostnames or secrets."""
    manifest = environment_manifest()
    versions: dict[str, str] = {
        "os": str(manifest.get("os") or platform.system() or "unknown"),
        "machine": str(manifest.get("machine") or platform.machine() or "unknown"),
        "python": str(manifest.get("python") or sys.version.split()[0]),
    }
    if manifest.get("numpy"):
        versions["numpy"] = str(manifest["numpy"])
    if manifest.get("jax"):
        versions["jax"] = str(manifest["jax"])
    if manifest.get("jaxlib"):
        versions["jaxlib"] = str(manifest["jaxlib"])
    if manifest.get("nvidia_driver"):
        versions["driver"] = str(manifest["nvidia_driver"])
    if manifest.get("cuda_version"):
        versions["runtime"] = f"cuda-{manifest['cuda_version']}"
    if extra:
        for k, v in extra.items():
            versions[str(k)] = str(v)
    return versions


def auto_profile_hardware(
    *,
    backend: str | None = None,
    device_class: str | None = None,
    epistemic_tier: EpistemicTier | str | None = None,
    ceilings: HardwareCeilings | Mapping[str, Any] | None = None,
    driver_runtime_versions: Mapping[str, str] | None = None,
    raw_device_identity: str | None = None,
    device_fingerprint_sha256: str | None = None,
    fingerprint_salt: str | None = None,
    output_path: str | Path | None = None,
) -> HardwareProfileSnapshot:
    """Emit a deterministic pre-benchmark hardware-ceiling snapshot, failing closed on gaps.

    When live accelerator probes do not report exact SRAM, compute, bandwidth, or memory
    alignment ceilings, this function fails closed with ``HardwareProfileError`` instead of
    silently inventing fallback defaults.
    """
    resolved_backend = backend.strip().lower() if isinstance(backend, str) else None
    resolved_class = device_class.strip() if isinstance(device_class, str) else None
    resolved_versions: dict[str, str] = probe_sanitized_host_versions(extra=driver_runtime_versions)
    resolved_identity = raw_device_identity

    if resolved_backend is None or resolved_backend == "cuda":
        gpus = enumerate_physical_gpus()
        if gpus:
            gpu = gpus[0]
            if resolved_backend is None:
                resolved_backend = "cuda"
            if resolved_class is None:
                resolved_class = f"nvidia-sm{gpu.sm[0]}{gpu.sm[1]}"
            if "driver" not in resolved_versions and gpu.driver_version:
                resolved_versions["driver"] = gpu.driver_version
            if "runtime" not in resolved_versions and gpu.cuda_version:
                resolved_versions["runtime"] = f"cuda-{gpu.cuda_version}"
            if resolved_identity is None and device_fingerprint_sha256 is None:
                # gpu.uuid_redacted is already salted/redacted by hardware.py.
                resolved_identity = (
                    f"cuda:{gpu.name}:sm{gpu.compute_capability}:{gpu.uuid_redacted}"
                )
        elif resolved_backend == "cuda":
            raise HardwareProfileError(
                "missing_hardware_device",
                "CUDA backend requested but no physical GPU was discovered",
            )

    if resolved_backend is None:
        resolved_backend = "cpu"
    if resolved_class is None:
        machine = platform.machine() or "unknown"
        resolved_class = f"host-{machine}"
    if "driver" not in resolved_versions:
        resolved_versions["driver"] = f"host-os-{platform.system().lower()}"
    if "runtime" not in resolved_versions:
        resolved_versions["runtime"] = f"python-{sys.version.split()[0]}"
    if resolved_identity is None and device_fingerprint_sha256 is None:
        resolved_identity = (
            f"{resolved_backend}:{resolved_class}:{resolved_versions['os']}:"
            f"{resolved_versions['machine']}:{resolved_versions['runtime']}"
        )

    if epistemic_tier is None:
        if resolved_backend == "mock":
            resolved_tier: EpistemicTier | str = EpistemicTier.T1_HOST_MOCK
        elif resolved_backend == "simulator":
            resolved_tier = EpistemicTier.T2_SIMULATOR
        else:
            # Never auto-promote an unverified host run to T3_MEASURED_SILICON.
            raise HardwareProfileError(
                "missing_epistemic_tier",
                "epistemic_tier must be explicitly declared (T1_HOST_MOCK, T2_SIMULATOR, "
                "or T3_MEASURED_SILICON) and is never guessed",
            )
    else:
        resolved_tier = epistemic_tier

    if ceilings is None:
        raise HardwareProfileError(
            "missing_required_capability",
            "hardware ceilings (peak_compute_gflops, sram_bytes, vram_bytes, "
            "memory_bandwidth_gbs, alignment_bytes, supported_dtypes) are unavailable from "
            "live probe; failing closed instead of guessing defaults",
        )

    snapshot = HardwareProfileSnapshot.build(
        backend=resolved_backend,
        device_class=resolved_class,
        epistemic_tier=resolved_tier,
        ceilings=ceilings,
        driver_runtime_versions=resolved_versions,
        raw_device_identity=resolved_identity,
        device_fingerprint_sha256=device_fingerprint_sha256,
        fingerprint_salt=fingerprint_salt,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(snapshot.to_canonical_json(), encoding="utf-8")
    return snapshot


def load_hardware_profile(path: str | Path) -> HardwareProfileSnapshot:
    """Load and fail-closed verify a serialized hardware profile snapshot from disk."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise HardwareProfileError("io_error", f"cannot read hardware profile: {exc}") from exc
    return HardwareProfileSnapshot.from_json(raw)


def profile_from_spec_file(
    spec_path: str | Path,
    *,
    output_path: str | Path | None = None,
) -> HardwareProfileSnapshot:
    """Build a deterministic hardware snapshot from an explicit capability specification file."""
    try:
        raw = Path(spec_path).read_bytes()
    except OSError as exc:
        raise HardwareProfileError("io_error", f"cannot read profile spec: {exc}") from exc
    spec = parse_strict_json_object(raw, context="HardwareProfileSpec")
    _scan_for_sensitive_identifiers(spec, "spec")
    allowed_spec_keys = {
        "backend",
        "device_class",
        "epistemic_tier",
        "ceilings",
        "driver_runtime_versions",
        "raw_device_identity",
        "device_fingerprint_sha256",
    }
    unknown = set(spec.keys()) - allowed_spec_keys
    if unknown:
        raise HardwareProfileError(
            "unknown_schema_field",
            f"spec: unknown field(s) {sorted(unknown)!r}",
        )
    return auto_profile_hardware(
        backend=spec.get("backend"),
        device_class=spec.get("device_class"),
        epistemic_tier=spec.get("epistemic_tier"),
        ceilings=spec.get("ceilings"),
        driver_runtime_versions=spec.get("driver_runtime_versions"),
        raw_device_identity=spec.get("raw_device_identity"),
        device_fingerprint_sha256=spec.get("device_fingerprint_sha256"),
        output_path=output_path,
    )


def format_epistemic_banner(tiers: Sequence[EpistemicTier]) -> str:
    """Return an explicit label summarizing the epistemic tiers present in a run."""
    unique = sorted({t.value for t in tiers})
    return ",".join(unique)
