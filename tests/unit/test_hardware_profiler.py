# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the fail-closed hardware-ceiling auto-profiler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from xlaxiom.cli import main
from xlaxiom.hardware_profiler import (
    HARDWARE_PROFILE_SCHEMA_VERSION,
    EpistemicTier,
    HardwareCeilings,
    HardwareProfileError,
    HardwareProfileSnapshot,
    auto_profile_hardware,
    load_hardware_profile,
    profile_from_spec_file,
    sanitize_device_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_ceilings() -> HardwareCeilings:
    return HardwareCeilings(
        peak_compute_gflops=1200.0,
        sram_bytes=262_144,
        vram_bytes=16 * 1024 * 1024 * 1024,
        memory_bandwidth_gbs=96.0,
        alignment_bytes=64,
        supported_dtypes=("fp32", "fp16", "bf16"),
    )


def _sample_versions() -> dict[str, str]:
    return {
        "driver": "host-os-test-1.0",
        "runtime": "python-3.13",
        "numpy": "2.2.0",
    }


def test_hardware_profile_deterministic_and_matches_schema(tmp_path: Path) -> None:
    raw_fake_uuid = "GPU-11111111-2222-3333-4444-555555555555"
    snap_a = HardwareProfileSnapshot.build(
        backend="cpu",
        device_class="x86_64-avx2-host",
        epistemic_tier=EpistemicTier.T1_HOST_MOCK,
        ceilings=_sample_ceilings(),
        driver_runtime_versions=_sample_versions(),
        raw_device_identity=raw_fake_uuid,
        fingerprint_salt="unit-test-salt",
    )
    snap_b = HardwareProfileSnapshot.build(
        backend="cpu",
        device_class="x86_64-avx2-host",
        epistemic_tier=EpistemicTier.T1_HOST_MOCK,
        ceilings=_sample_ceilings(),
        driver_runtime_versions=_sample_versions(),
        raw_device_identity=raw_fake_uuid,
        fingerprint_salt="unit-test-salt",
    )
    assert snap_a.to_canonical_json() == snap_b.to_canonical_json()
    assert snap_a.snapshot_sha256 == snap_b.snapshot_sha256
    assert snap_a.schema_version == HARDWARE_PROFILE_SCHEMA_VERSION
    assert raw_fake_uuid not in snap_a.to_canonical_json()
    assert snap_a.device_fingerprint_sha256 == sanitize_device_fingerprint(
        raw_fake_uuid, salt="unit-test-salt"
    )

    schema = json.loads(
        (REPO_ROOT / "docs" / "schemas" / "hardware-profile-v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    emitted = json.loads(snap_a.to_canonical_json())
    assert set(emitted.keys()) == set(schema["required"])
    assert set(emitted["ceilings"].keys()) == set(schema["properties"]["ceilings"]["required"])

    out_path = tmp_path / "hw_profile.json"
    out_path.write_text(snap_a.to_canonical_json(), encoding="utf-8")
    loaded = load_hardware_profile(out_path)
    assert loaded == snap_a


def test_hardware_profile_fails_closed_on_missing_capabilities_and_alignment() -> None:
    # Missing ceilings entirely when auto-profiling fails closed.
    with pytest.raises(HardwareProfileError) as err:
        auto_profile_hardware(
            backend="cpu",
            device_class="host-cpu",
            epistemic_tier=EpistemicTier.T1_HOST_MOCK,
            ceilings=None,
        )
    assert err.value.code == "missing_required_capability"

    # Missing epistemic tier on non-mock backend fails closed.
    with pytest.raises(HardwareProfileError) as err:
        auto_profile_hardware(
            backend="cpu",
            device_class="host-cpu",
            epistemic_tier=None,
            ceilings=_sample_ceilings(),
        )
    assert err.value.code == "missing_epistemic_tier"

    # Unknown / missing alignment_bytes fails closed instead of guessing defaults.
    bad_ceilings: dict[str, Any] = _sample_ceilings().to_dict()
    del bad_ceilings["alignment_bytes"]
    with pytest.raises(HardwareProfileError) as err:
        HardwareCeilings.from_dict(bad_ceilings)
    assert err.value.code == "unknown_alignment_constraint"

    # Non-power-of-two alignment fails closed.
    non_pow2 = _sample_ceilings().to_dict()
    non_pow2["alignment_bytes"] = 96
    with pytest.raises(HardwareProfileError) as err:
        HardwareCeilings.from_dict(non_pow2)
    assert err.value.code == "invalid_alignment_constraint"

    # Missing SRAM ceiling fails closed.
    missing_sram = _sample_ceilings().to_dict()
    del missing_sram["sram_bytes"]
    with pytest.raises(HardwareProfileError) as err:
        HardwareCeilings.from_dict(missing_sram)
    assert err.value.code == "missing_required_capability"


def test_hardware_profile_enforces_epistemic_tier_separation() -> None:
    # Mock backend cannot claim T3_MEASURED_SILICON.
    with pytest.raises(HardwareProfileError) as err:
        HardwareProfileSnapshot.build(
            backend="mock",
            device_class="mock-accelerator",
            epistemic_tier=EpistemicTier.T3_MEASURED_SILICON,
            ceilings=_sample_ceilings(),
            driver_runtime_versions={"driver": "550.54", "runtime": "cuda-12.4"},
            raw_device_identity="mock-dev-0",
        )
    assert err.value.code == "epistemic_tier_violation"

    # Simulator backend cannot claim T3_MEASURED_SILICON.
    with pytest.raises(HardwareProfileError) as err:
        HardwareProfileSnapshot.build(
            backend="simulator",
            device_class="sram-cycle-sim",
            epistemic_tier=EpistemicTier.T3_MEASURED_SILICON,
            ceilings=_sample_ceilings(),
            driver_runtime_versions={"driver": "sim-1.0", "runtime": "sim-1.0"},
            raw_device_identity="sim-dev-0",
        )
    assert err.value.code == "epistemic_tier_violation"

    # T3_MEASURED_SILICON cannot use mock/unknown driver strings.
    with pytest.raises(HardwareProfileError) as err:
        HardwareProfileSnapshot.build(
            backend="cuda",
            device_class="nvidia-sm80",
            epistemic_tier=EpistemicTier.T3_MEASURED_SILICON,
            ceilings=_sample_ceilings(),
            driver_runtime_versions={"driver": "unknown", "runtime": "cuda-12.4"},
            raw_device_identity="cuda-dev-0",
        )
    assert err.value.code == "epistemic_tier_violation"


def test_hardware_profile_rejects_raw_uuid_pci_bdf_and_secrets() -> None:
    # Raw UUID embedded in device_class must fail closed.
    with pytest.raises(HardwareProfileError) as err:
        HardwareProfileSnapshot.build(
            backend="cpu",
            device_class="gpu-12345678-1234-1234-1234-123456789abc",
            epistemic_tier=EpistemicTier.T1_HOST_MOCK,
            ceilings=_sample_ceilings(),
            driver_runtime_versions=_sample_versions(),
            raw_device_identity="safe-id",
        )
    assert err.value.code == "sensitive_identifier_detected"

    # Raw PCI BDF embedded in driver_runtime_versions must fail closed.
    with pytest.raises(HardwareProfileError) as err:
        HardwareProfileSnapshot.build(
            backend="cpu",
            device_class="host-x86",
            epistemic_tier=EpistemicTier.T1_HOST_MOCK,
            ceilings=_sample_ceilings(),
            driver_runtime_versions={**_sample_versions(), "bus": "0000:3b:00.0"},
            raw_device_identity="safe-id",
        )
    assert err.value.code == "sensitive_identifier_detected"

    # Forbidden raw key like serial_number in parsed JSON fails closed.
    snap = HardwareProfileSnapshot.build(
        backend="simulator",
        device_class="sim-v1",
        epistemic_tier=EpistemicTier.T2_SIMULATOR,
        ceilings=_sample_ceilings(),
        driver_runtime_versions=_sample_versions(),
        raw_device_identity="sim-0",
    )
    tampered = snap.to_dict()
    tampered["serial_number"] = "SN-99999"
    with pytest.raises(HardwareProfileError) as err:
        HardwareProfileSnapshot.from_dict(tampered)
    assert err.value.code == "sensitive_field_forbidden"


def test_hardware_profile_tamper_and_cli_spec_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_path = tmp_path / "spec.json"
    out_path = tmp_path / "snapshot.json"
    spec_payload = {
        "backend": "simulator",
        "device_class": "xlaxiom-sram-sim-v1",
        "epistemic_tier": EpistemicTier.T2_SIMULATOR.value,
        "ceilings": _sample_ceilings().to_dict(),
        "driver_runtime_versions": _sample_versions(),
        "raw_device_identity": "sim-profile-0",
    }
    spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

    rc = main(["hw-profile", "--spec", str(spec_path), "--output", str(out_path)])
    assert rc == 0
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["epistemic_tier"] == "T2_SIMULATOR"
    assert out_path.is_file()
    loaded = profile_from_spec_file(spec_path)
    assert loaded.snapshot_sha256 == emitted["snapshot_sha256"]

    # Mutate 1 byte in saved snapshot -> fails digest check.
    tampered_doc = json.loads(out_path.read_text(encoding="utf-8"))
    tampered_doc["ceilings"]["sram_bytes"] += 64
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered_doc), encoding="utf-8")
    with pytest.raises(HardwareProfileError) as err:
        load_hardware_profile(tampered_path)
    assert err.value.code == "snapshot_digest_mismatch"

    # CLI without spec or ceilings fails closed with exit code 2.
    rc_fail = main(["hw-profile", "--backend", "cpu", "--epistemic-tier", "T1_HOST_MOCK"])
    assert rc_fail == 2
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["status"] == "rejected"
    assert err_out["error_code"] == "missing_required_capability"
