# SPDX-License-Identifier: Apache-2.0
"""Unit tests for xlaxiom package exports, `xlaxiom compile`, and `xlaxiom receipt verify`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import xlaxiom
from xlaxiom import (
    COMPILE_SCHEMA_VERSION,
    RECEIPT_SCHEMA_VERSION,
    CompilationReceipt,
    CompiledWorkloadArtifact,
    IncrementalReceiptCache,
    MerkleInclusionProof,
    ModuleCostReport,
    PassRecord,
    PassWitness,
    PrecisionContract,
    ReceiptVerificationError,
    compile_workload_with_receipt,
    verify_receipt_json,
)
from xlaxiom.cli import main
from xlaxiom.model import InputSpec, Node, Workload
from xlaxiom.storage import CaseArtifact, save_case


def _write_test_case(path: Path) -> Path:
    workload = Workload(
        identifier="cli-compile-cse-dce",
        seed=17,
        inputs=(
            InputSpec("x", (4, 4), dtype="float32"),
            InputSpec("y", (4, 4), dtype="float32"),
        ),
        nodes=(
            Node("add", ("x", "y"), "sum_a"),
            Node("add", ("x", "y"), "sum_b"),
            Node("mul", ("sum_a", "sum_b"), "prod"),
            Node("neg", ("prod",), "dead_neg"),
        ),
        outputs=("prod",),
    )
    return save_case(path, CaseArtifact(workload=workload, provenance="unit-test"))


def test_public_receipt_and_interop_exports() -> None:
    expected = {
        "COMPILE_SCHEMA_VERSION": COMPILE_SCHEMA_VERSION,
        "CompiledWorkloadArtifact": CompiledWorkloadArtifact,
        "IncrementalReceiptCache": IncrementalReceiptCache,
        "ModuleCostReport": ModuleCostReport,
        "compile_workload_with_receipt": compile_workload_with_receipt,
        "RECEIPT_SCHEMA_VERSION": RECEIPT_SCHEMA_VERSION,
        "CompilationReceipt": CompilationReceipt,
        "MerkleInclusionProof": MerkleInclusionProof,
        "PassRecord": PassRecord,
        "PassWitness": PassWitness,
        "PrecisionContract": PrecisionContract,
        "ReceiptVerificationError": ReceiptVerificationError,
        "verify_receipt_json": verify_receipt_json,
    }
    for name, obj in expected.items():
        assert name in xlaxiom.__all__
        assert getattr(xlaxiom, name) is obj


def test_cli_compile_cache_miss_then_hit_and_receipt_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write_test_case(tmp_path / "case.json")
    cache_dir = tmp_path / "cache"
    report_path = tmp_path / "compile_report.json"
    hmac_key_hex = b"cli-receipt-test-key".hex()

    exit_first = main(
        [
            "compile",
            "--case",
            str(case_path),
            "--cache-dir",
            str(cache_dir),
            "--hmac-key-hex",
            hmac_key_hex,
            "--output",
            str(report_path),
        ]
    )
    assert exit_first == 0
    first_summary = json.loads(capsys.readouterr().out)
    assert first_summary["cache_hit"] is False
    assert first_summary["engine"] in {"xlaxiom-compile-rust", "python-fallback"}
    assert len(first_summary["workload_sha256"]) == 64
    assert len(first_summary["cache_key"]) == 64
    assert len(first_summary["receipt_sha256"]) == 64
    assert first_summary["cost_before"]["op_count"] >= first_summary["cost_after"]["op_count"]

    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_payload["schema_version"] == COMPILE_SCHEMA_VERSION
    assert report_payload["receipt"]["receipt_sha256"] == first_summary["receipt_sha256"]

    # Second run hits the content-addressed cache.
    exit_second = main(
        [
            "compile",
            "--case",
            str(case_path),
            "--cache-dir",
            str(cache_dir),
            "--hmac-key-hex",
            hmac_key_hex,
        ]
    )
    assert exit_second == 0
    second_summary = json.loads(capsys.readouterr().out)
    assert second_summary["cache_hit"] is True
    assert second_summary["cache_key"] == first_summary["cache_key"]
    assert second_summary["receipt_sha256"] == first_summary["receipt_sha256"]

    # Extract receipt from the cached artifact and verify it via CLI.
    cache_entry = json.loads((cache_dir / f"{first_summary['cache_key']}.json").read_text("utf-8"))
    receipt_obj = CompilationReceipt.from_json_value(cache_entry["receipt"])
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(receipt_obj.to_canonical_json(), encoding="utf-8")

    verify_exit = main(
        [
            "receipt",
            "verify",
            "--receipt",
            str(receipt_path),
            "--hmac-key-hex",
            hmac_key_hex,
        ]
    )
    assert verify_exit == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["status"] == "verified"
    assert verify_out["schema_version"] == RECEIPT_SCHEMA_VERSION
    assert verify_out["receipt_sha256"] == first_summary["receipt_sha256"]
    assert verify_out["merkle_root"] == receipt_obj.merkle_root
    assert verify_out["source_ir_sha256"] == receipt_obj.source_ir_sha256
    assert verify_out["target_ir_sha256"] == receipt_obj.target_ir_sha256
    assert verify_out["pass_count"] == receipt_obj.pass_count


def test_cli_receipt_verify_positive_tampered_and_wrong_hmac(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hmac_key = b"receipt-verify-cli-key"
    source_sha = "1" * 64
    mesh_sha = "2" * 64
    output_sha = "3" * 64
    contract = PrecisionContract(
        dtype="f32",
        max_ulp=1,
        preserve_signed_zero=True,
        preserve_nan=True,
        preserve_subnormals=True,
        allow_fast_math=False,
    )
    receipt = CompilationReceipt.build(
        source_ir_sha256=source_sha,
        mesh_commitment_sha256=mesh_sha,
        precision_contract=contract,
        pass_records=[
            PassRecord(
                pass_name="cse",
                output_ir_sha256=output_sha,
                observed_max_ulp=0,
                signed_zero_preserved=True,
                nan_preserved=True,
                subnormals_preserved=True,
            )
        ],
        hmac_key=hmac_key,
    )
    canonical_json = receipt.to_canonical_json()
    receipt_path = tmp_path / "valid_receipt.json"
    receipt_path.write_text(canonical_json, encoding="utf-8")

    # 1. Valid receipt without HMAC key check and with matching HMAC key.
    assert main(["receipt", "verify", "--receipt", str(receipt_path)]) == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["status"] == "verified"
    assert out_ok["pass_count"] == 1

    assert (
        main(
            [
                "receipt",
                "verify",
                "--receipt",
                str(receipt_path),
                "--hmac-key-hex",
                hmac_key.hex(),
            ]
        )
        == 0
    )
    out_hmac_ok = json.loads(capsys.readouterr().out)
    assert out_hmac_ok["status"] == "verified"

    # 2. Pretty-printed receipt rejected under strict canonical mode, accepted with --non-strict.
    pretty_path = tmp_path / "pretty_receipt.json"
    pretty_path.write_text(json.dumps(receipt.to_json_value(), indent=2), encoding="utf-8")
    assert main(["receipt", "verify", "--receipt", str(pretty_path)]) == 2
    out_strict_fail = json.loads(capsys.readouterr().out)
    assert out_strict_fail["status"] == "rejected"
    assert out_strict_fail["error_code"] == "non_canonical_whitespace"

    assert main(["receipt", "verify", "--receipt", str(pretty_path), "--non-strict"]) == 0
    out_non_strict = json.loads(capsys.readouterr().out)
    assert out_non_strict["status"] == "verified"

    # 3. Tampered receipt JSON returns exit 2.
    tampered_path = tmp_path / "tampered_receipt.json"
    flipped = "0" if receipt.source_ir_sha256[0] != "0" else "1"
    tampered_json = canonical_json.replace(
        receipt.source_ir_sha256,
        flipped + receipt.source_ir_sha256[1:],
        1,
    )
    tampered_path.write_text(tampered_json, encoding="utf-8")
    assert main(["receipt", "verify", "--receipt", str(tampered_path)]) == 2
    out_tampered = json.loads(capsys.readouterr().out)
    assert out_tampered["status"] == "rejected"
    assert out_tampered["error_code"]

    # 4. Wrong HMAC key returns exit 2.
    wrong_key_hex = b"wrong-hmac-key".hex()
    assert (
        main(
            [
                "receipt",
                "verify",
                "--receipt",
                str(receipt_path),
                "--hmac-key-hex",
                wrong_key_hex,
            ]
        )
        == 2
    )
    out_wrong_hmac = json.loads(capsys.readouterr().out)
    assert out_wrong_hmac["status"] == "rejected"
    assert out_wrong_hmac["error_code"] == "hmac_tag_mismatch"

    # 5. Missing file and invalid hex key return exit 2 cleanly.
    assert main(["receipt", "verify", "--receipt", str(tmp_path / "missing.json")]) == 2
    out_missing = json.loads(capsys.readouterr().out)
    assert out_missing["status"] == "rejected"
    assert out_missing["error_code"] == "io_error"

    assert (
        main(
            [
                "receipt",
                "verify",
                "--receipt",
                str(receipt_path),
                "--hmac-key-hex",
                "not-hex",
            ]
        )
        == 2
    )
    out_bad_hex = json.loads(capsys.readouterr().out)
    assert out_bad_hex["status"] == "rejected"
    assert out_bad_hex["error_code"] == "invalid_hmac_key_hex"


def test_cli_receipt_bind_and_verify_binding_roundtrip_and_tamper(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    artifact_file = tmp_path / "xlaxiom-compile.bin"
    artifact_file.write_bytes(b"deterministic-release-artifact-payload-v3.4.0")

    hmac_key = b"binding-cli-test-key"
    receipt = CompilationReceipt.build(
        source_ir_sha256="a" * 64,
        mesh_commitment_sha256="b" * 64,
        precision_contract=PrecisionContract(
            dtype="f32",
            max_ulp=0,
            preserve_signed_zero=True,
            preserve_nan=True,
            preserve_subnormals=True,
            allow_fast_math=False,
        ),
        pass_records=[
            PassRecord(
                pass_name="egraph-equality-saturation",
                output_ir_sha256="c" * 64,
                observed_max_ulp=0,
                signed_zero_preserved=True,
                nan_preserved=True,
                subnormals_preserved=True,
            )
        ],
        hmac_key=hmac_key,
    )
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(receipt.to_canonical_json(), encoding="utf-8")

    binding_path = tmp_path / "binding.json"
    commit_sha = "71dc9d8123456789abcdef0123456789abcdef01"
    toolchain = "rustc 1.100.0 (test)"

    rc_bind = main(
        [
            "receipt",
            "bind",
            "--artifact",
            str(artifact_file),
            "--receipt",
            str(receipt_path),
            "--toolchain-version",
            toolchain,
            "--git-commit-sha",
            commit_sha,
            "--param",
            "profile=release",
            "--param",
            "target=x86_64-unknown-linux-gnu",
            "--hmac-key-hex",
            hmac_key.hex(),
            "--output",
            str(binding_path),
        ]
    )
    assert rc_bind == 0
    bind_out = json.loads(capsys.readouterr().out)
    assert bind_out["status"] == "bound"
    assert bind_out["schema_version"] == "xlaxiom.artifact-binding.v1"
    assert bind_out["has_hmac"] is True
    assert binding_path.is_file()

    # Validate emitted binding JSON matches docs/schemas/artifact-binding-v1.schema.json keys.
    schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "docs"
            / "schemas"
            / "artifact-binding-v1.schema.json"
        ).read_text(encoding="utf-8")
    )
    emitted = json.loads(binding_path.read_text(encoding="utf-8"))
    assert set(emitted.keys()) == set(schema["required"])

    # Full positive verification with artifact, receipt, toolchain, commit, params, and HMAC.
    rc_ok = main(
        [
            "receipt",
            "verify-binding",
            "--binding",
            str(binding_path),
            "--artifact",
            str(artifact_file),
            "--receipt",
            str(receipt_path),
            "--toolchain-version",
            toolchain,
            "--git-commit-sha",
            commit_sha,
            "--param",
            "target=x86_64-unknown-linux-gnu",
            "--param",
            "profile=release",
            "--hmac-key-hex",
            hmac_key.hex(),
        ]
    )
    assert rc_ok == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["status"] == "verified"
    assert verify_out["binding_sha256"] == bind_out["binding_sha256"]

    # Artifact bit-flip must fail closed with exit 2.
    tampered_artifact = tmp_path / "tampered.bin"
    tampered_artifact.write_bytes(b"tampered-release-artifact-payload-v3.4.0")
    rc_bad_art = main(
        [
            "receipt",
            "verify-binding",
            "--binding",
            str(binding_path),
            "--artifact",
            str(tampered_artifact),
        ]
    )
    assert rc_bad_art == 2
    bad_art_out = json.loads(capsys.readouterr().out)
    assert bad_art_out["status"] == "rejected"
    assert bad_art_out["error_code"] == "artifact_hash_mismatch"

    # Requiring Ed25519 on an unsigned binding fails closed.
    rc_no_ed = main(
        [
            "receipt",
            "verify-binding",
            "--binding",
            str(binding_path),
            "--require-ed25519",
        ]
    )
    assert rc_no_ed == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "missing_ed25519_signature"
