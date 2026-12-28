# SPDX-License-Identifier: Apache-2.0
"""Unit and negative tamper tests for Ed25519-signed provenance receipts and verifier CLI."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from xlaxiom.cli import main
from xlaxiom.hardware_profiler import (
    EpistemicTier,
    HardwareCeilings,
    HardwareProfileSnapshot,
)
from xlaxiom.provenance_receipt import (
    PROVENANCE_RECEIPT_SCHEMA_VERSION,
    ProvenanceMetrics,
    ProvenanceReceipt,
    verify_provenance_receipt_json,
)
from xlaxiom.receipts import ReceiptVerificationError, _find_openssl_executable

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_receipt.py"


def _generate_ephemeral_ed25519_key(tmp_path: Path, name: str = "ephemeral.pem") -> Path:
    """Generate a throwaway Ed25519 private key strictly inside pytest tmp_path."""
    openssl = _find_openssl_executable()
    assert openssl is not None, "OpenSSL executable is required for Ed25519 receipt tests"
    key_path = tmp_path / name
    proc = subprocess.run(
        [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(key_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"OpenSSL genpkey failed: {proc.stderr}"
    return key_path


def _sample_hw_profile(tier: EpistemicTier = EpistemicTier.T1_HOST_MOCK) -> HardwareProfileSnapshot:
    backend = "simulator" if tier is EpistemicTier.T2_SIMULATOR else "cpu"
    return HardwareProfileSnapshot.build(
        backend=backend,
        device_class="x86_64-host-mock" if tier is EpistemicTier.T1_HOST_MOCK else "sim-sram-v1",
        epistemic_tier=tier,
        ceilings=HardwareCeilings(
            peak_compute_gflops=1000.0,
            sram_bytes=262_144,
            vram_bytes=8 * 1024 * 1024 * 1024,
            memory_bandwidth_gbs=80.0,
            alignment_bytes=64,
            supported_dtypes=("fp32", "bf16"),
        ),
        driver_runtime_versions={"driver": "host-test-1.0", "runtime": "python-3.13"},
        raw_device_identity=f"ephemeral-device-{tier.value}",
        fingerprint_salt="receipt-test-salt",
    )


def _sample_metrics() -> ProvenanceMetrics:
    return ProvenanceMetrics(
        latency_ms=1.25,
        peak_memory_bytes=4_194_304,
        numerical_error_max_abs=1.5e-7,
        numerical_error_max_ulp=1,
        compile_time_ms=18.5,
    )


def _build_signed_fixture(
    tmp_path: Path,
) -> tuple[Path, HardwareProfileSnapshot, Path, ProvenanceReceipt]:
    key_path = _generate_ephemeral_ed25519_key(tmp_path)
    hw_profile = _sample_hw_profile(EpistemicTier.T1_HOST_MOCK)
    ir_path = tmp_path / "graph.mlir"
    ir_bytes = (
        b"module @test_kernel { func.func @main(%x: tensor<4x4xf32>) -> "
        b"tensor<4x4xf32> { return %x : tensor<4x4xf32> } }\n"
    )
    ir_path.write_bytes(ir_bytes)
    ir_sha = hashlib.sha256(ir_bytes).hexdigest()

    receipt = ProvenanceReceipt.build_and_sign(
        input_ir_sha256=ir_sha,
        compiler_commit_sha="a" * 40,
        hardware_profile=hw_profile,
        lowering_flags={"fast_math": False, "opt_level": 2, "tile_k": 32, "target": "host-mock"},
        metrics=_sample_metrics(),
        private_key_pem=key_path,
    )
    return key_path, hw_profile, ir_path, receipt


def test_signed_receipt_matches_schema_and_verifies_via_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _key_path, hw_profile, ir_path, receipt = _build_signed_fixture(tmp_path)

    schema = json.loads(
        (REPO_ROOT / "docs" / "schemas" / "receipt.schema.json").read_text(encoding="utf-8")
    )
    emitted = json.loads(receipt.to_canonical_json())
    assert emitted["schema_version"] == PROVENANCE_RECEIPT_SCHEMA_VERSION
    assert set(emitted.keys()) == set(schema["required"])
    assert set(emitted["metrics"].keys()) == set(schema["properties"]["metrics"]["required"])
    assert set(emitted["signature"].keys()) == set(schema["properties"]["signature"]["required"])

    receipt_path = tmp_path / "receipt.json"
    hw_path = tmp_path / "hardware_profile.json"
    receipt_path.write_text(receipt.to_canonical_json(), encoding="utf-8")
    hw_path.write_text(hw_profile.to_canonical_json(), encoding="utf-8")

    # Verify via integrated xlaxiom CLI.
    rc_cli = main(
        [
            "provenance-verify",
            "--receipt",
            str(receipt_path),
            "--hardware-profile",
            str(hw_path),
            "--input-ir",
            str(ir_path),
            "--expected-pubkey-fingerprint",
            receipt.signature.public_key_fingerprint_sha256,
            "--expected-tier",
            EpistemicTier.T1_HOST_MOCK.value,
        ]
    )
    assert rc_cli == 0
    out_cli = json.loads(capsys.readouterr().out)
    assert out_cli["status"] == "verified"
    assert out_cli["payload_sha256"] == receipt.payload_sha256
    assert (
        out_cli["public_key_fingerprint_sha256"] == receipt.signature.public_key_fingerprint_sha256
    )

    # Verify via standalone scripts/verify_receipt.py CLI subprocess.
    proc = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--receipt",
            str(receipt_path),
            "--hardware-profile",
            str(hw_path),
            "--input-ir",
            str(ir_path),
            "--expected-pubkey-fingerprint",
            receipt.signature.public_key_fingerprint_sha256,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out_sub = json.loads(proc.stdout)
    assert out_sub["status"] == "verified"
    assert out_sub["epistemic_tier"] == "T1_HOST_MOCK"


def test_receipt_negative_tamper_matrix_fails_closed(tmp_path: Path) -> None:
    _key_path, hw_profile, _ir_path, receipt = _build_signed_fixture(tmp_path)
    base_dict = receipt.to_dict()
    canonical = receipt.to_canonical_json()

    # 1. Mutate payload metric -> payload hash mismatch.
    mutated_metric = json.loads(canonical)
    mutated_metric["metrics"]["latency_ms"] = 1.26
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(json.dumps(mutated_metric), strict_canonical=False)
    assert err.value.code == "payload_hash_mismatch"

    # 2. Mutate payload and recompute payload_sha256 without valid re-sign -> Ed25519 fails.
    rehashed = json.loads(canonical)
    rehashed["metrics"]["latency_ms"] = 0.50
    recomputed_receipt = ProvenanceReceipt.from_dict(rehashed)
    rehashed["payload_sha256"] = recomputed_receipt.compute_payload_sha256_bytes().hex()
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(json.dumps(rehashed), strict_canonical=False)
    assert err.value.code == "ed25519_signature_mismatch"

    # 3. Flip 1 hex nibble in payload_sha256 -> fails.
    bad_hash = json.loads(canonical)
    orig_h = bad_hash["payload_sha256"]
    bad_hash["payload_sha256"] = ("0" if orig_h[0] != "0" else "1") + orig_h[1:]
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(json.dumps(bad_hash), strict_canonical=False)
    assert err.value.code == "payload_hash_mismatch"

    # 4. Flip 1 hex nibble in Ed25519 signature -> fails.
    bad_sig = json.loads(canonical)
    orig_s = bad_sig["signature"]["signature_hex"]
    bad_sig["signature"]["signature_hex"] = ("0" if orig_s[0] != "0" else "1") + orig_s[1:]
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(json.dumps(bad_sig), strict_canonical=False)
    assert err.value.code == "ed25519_signature_mismatch"

    # 5. Flip 1 hex nibble in public_key_fingerprint_sha256 -> fails.
    bad_fp = json.loads(canonical)
    orig_fp = bad_fp["signature"]["public_key_fingerprint_sha256"]
    bad_fp["signature"]["public_key_fingerprint_sha256"] = (
        "0" if orig_fp[0] != "0" else "1"
    ) + orig_fp[1:]
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(json.dumps(bad_fp), strict_canonical=False)
    assert err.value.code == "public_key_fingerprint_mismatch"

    # 6. Inject unknown schema field at top-level, metrics, and signature -> fails.
    for inject_target in ("top", "metrics", "signature"):
        extra: dict[str, Any] = json.loads(canonical)
        if inject_target == "top":
            extra["rogue_field"] = "injected"
        elif inject_target == "metrics":
            extra["metrics"]["rogue_metric"] = 42
        else:
            extra["signature"]["rogue_sig_meta"] = "x"
        with pytest.raises(ReceiptVerificationError) as err:
            verify_provenance_receipt_json(json.dumps(extra), strict_canonical=False)
        assert err.value.code == "unknown_json_field"

    # 7. Inject whitespace byte into strict canonical receipt -> fails.
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(canonical + " ", strict_canonical=True)
    assert err.value.code == "non_canonical_receipt_bytes"

    # 8. Cross-check against a different hardware profile tier -> fails.
    other_hw = _sample_hw_profile(EpistemicTier.T2_SIMULATOR)
    with pytest.raises(ReceiptVerificationError) as err:
        verify_provenance_receipt_json(canonical, expected_hardware_profile=other_hw)
    assert err.value.code == "hardware_profile_hash_mismatch"

    # 9. Standalone CLI exits non-zero (2) on tampered file.
    tampered_path = tmp_path / "tampered_receipt.json"
    tampered_path.write_text(json.dumps(bad_sig), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--receipt", str(tampered_path), "--non-strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    err_payload = json.loads(proc.stdout)
    assert err_payload["status"] == "rejected"
    assert err_payload["error_code"] == "ed25519_signature_mismatch"

    # Sanity check original still verifies against its hardware profile.
    verified = verify_provenance_receipt_json(
        canonical,
        expected_hardware_profile=hw_profile,
        expected_public_key_fingerprint_sha256=base_dict["signature"][
            "public_key_fingerprint_sha256"
        ],
    )
    assert verified == receipt


def test_receipt_any_tampered_byte_fails_closed(tmp_path: Path) -> None:
    """Mutating any single byte across payload, hashes, or signature fails verification."""
    _key_path, _hw_profile, _ir_path, receipt = _build_signed_fixture(tmp_path)
    raw = receipt.to_canonical_json().encode("utf-8")
    # Sample every 17th byte plus first and last bytes across the entire canonical payload.
    positions = sorted({0, len(raw) - 1, *range(1, len(raw) - 1, 17)})
    for pos in positions:
        mutated = bytearray(raw)
        mutated[pos] = ord("x") if mutated[pos] != ord("x") else ord("y")
        with pytest.raises(ReceiptVerificationError):
            verify_provenance_receipt_json(bytes(mutated), strict_canonical=True)
