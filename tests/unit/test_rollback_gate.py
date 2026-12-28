# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the fail-closed CI/CD rollback gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from xlaxiom.hardware_profiler import (
    EpistemicTier,
    HardwareCeilings,
    HardwareProfileSnapshot,
)
from xlaxiom.provenance_receipt import ProvenanceMetrics, ProvenanceReceipt
from xlaxiom.receipts import _find_openssl_executable
from xlaxiom.rollback_gate import (
    ROLLBACK_GATE_SCHEMA_VERSION,
    RollbackThresholds,
    evaluate_rollback_gate_files,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ROLLBACK_SCRIPT = REPO_ROOT / "scripts" / "rollback_gate.py"


def _ephemeral_key(tmp_path: Path, name: str = "gate_ephemeral.pem") -> Path:
    openssl = _find_openssl_executable()
    assert openssl is not None
    key_path = tmp_path / name
    proc = subprocess.run(
        [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(key_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return key_path


def _hw(tier: EpistemicTier = EpistemicTier.T1_HOST_MOCK) -> HardwareProfileSnapshot:
    return HardwareProfileSnapshot.build(
        backend="simulator" if tier is EpistemicTier.T2_SIMULATOR else "cpu",
        device_class="host-mock" if tier is EpistemicTier.T1_HOST_MOCK else "sim-v1",
        epistemic_tier=tier,
        ceilings=HardwareCeilings(
            peak_compute_gflops=1000.0,
            sram_bytes=262_144,
            vram_bytes=8 * 1024 * 1024 * 1024,
            memory_bandwidth_gbs=80.0,
            alignment_bytes=64,
            supported_dtypes=("fp32",),
        ),
        driver_runtime_versions={"driver": "host-1.0", "runtime": "python-3.13"},
        raw_device_identity=f"gate-dev-{tier.value}",
        fingerprint_salt="gate-salt",
    )


def _write_receipt(
    path: Path,
    *,
    key_path: Path,
    metrics: ProvenanceMetrics,
    tier: EpistemicTier = EpistemicTier.T1_HOST_MOCK,
    ir_sha: str = "1" * 64,
    commit_sha: str = "a" * 40,
) -> ProvenanceReceipt:
    receipt = ProvenanceReceipt.build_and_sign(
        input_ir_sha256=ir_sha,
        compiler_commit_sha=commit_sha,
        hardware_profile=_hw(tier),
        lowering_flags={"opt_level": 2, "fast_math": False},
        metrics=metrics,
        private_key_pem=key_path,
    )
    path.write_text(receipt.to_canonical_json(), encoding="utf-8")
    return receipt


def test_rollback_gate_passes_within_budgets_and_emits_artifacts(tmp_path: Path) -> None:
    key = _ephemeral_key(tmp_path)
    baseline_path = tmp_path / "golden.json"
    candidate_path = tmp_path / "candidate.json"
    out_json = tmp_path / "gate_diff.json"
    out_md = tmp_path / "gate_comment.md"

    base_r = _write_receipt(
        baseline_path,
        key_path=key,
        metrics=ProvenanceMetrics(
            latency_ms=10.0,
            peak_memory_bytes=1_000_000,
            numerical_error_max_abs=1e-7,
            numerical_error_max_ulp=1,
            compile_time_ms=50.0,
        ),
    )
    _write_receipt(
        candidate_path,
        key_path=key,
        commit_sha="b" * 40,
        metrics=ProvenanceMetrics(
            latency_ms=10.2,  # +2% <= 5%
            peak_memory_bytes=1_020_000,  # +2% <= 5%
            numerical_error_max_abs=2e-7,  # +1e-7 <= 1e-6
            numerical_error_max_ulp=1,  # +0 <= 0
            compile_time_ms=52.0,  # +4% <= 10%
        ),
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(ROLLBACK_SCRIPT),
            "--baseline",
            str(baseline_path),
            "--candidate",
            str(candidate_path),
            "--expected-pubkey-fingerprint",
            base_r.signature.public_key_fingerprint_sha256,
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema_version"] == ROLLBACK_GATE_SCHEMA_VERSION
    assert report["decision"] == "PASS"
    assert report["passed"] is True
    assert report["exit_code"] == 0
    assert report["reasons"] == []
    assert len(report["metric_diffs"]) == 5
    md = out_md.read_text(encoding="utf-8")
    assert "[PASS]" in md
    assert "latency_ms" in md


def test_rollback_gate_fails_closed_on_every_regression_dimension(tmp_path: Path) -> None:
    key = _ephemeral_key(tmp_path)
    baseline_path = tmp_path / "golden.json"
    base_metrics = ProvenanceMetrics(
        latency_ms=10.0,
        peak_memory_bytes=1_000_000,
        numerical_error_max_abs=1e-7,
        numerical_error_max_ulp=1,
        compile_time_ms=50.0,
    )
    _write_receipt(baseline_path, key_path=key, metrics=base_metrics)

    cases = [
        (
            "latency_regression",
            ProvenanceMetrics(11.0, 1_000_000, 1e-7, 1, 50.0),  # +10% > 5%
        ),
        (
            "peak_memory_regression",
            ProvenanceMetrics(10.0, 1_100_000, 1e-7, 1, 50.0),  # +10% > 5%
        ),
        (
            "numerical_abs_drift",
            ProvenanceMetrics(10.0, 1_000_000, 5e-5, 1, 50.0),  # +4.99e-5 > 1e-6
        ),
        (
            "numerical_ulp_drift",
            ProvenanceMetrics(10.0, 1_000_000, 1e-7, 3, 50.0),  # +2 ULP > 0
        ),
        (
            "compile_time_regression",
            ProvenanceMetrics(10.0, 1_000_000, 1e-7, 1, 60.0),  # +20% > 10%
        ),
    ]

    for expected_code, regressed_metrics in cases:
        cand_path = tmp_path / f"cand_{expected_code}.json"
        _write_receipt(cand_path, key_path=key, metrics=regressed_metrics, commit_sha="c" * 40)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROLLBACK_SCRIPT),
                "--baseline",
                str(baseline_path),
                "--candidate",
                str(cand_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, f"{expected_code} should trigger non-zero rollback exit code"
        payload = json.loads(proc.stdout)
        assert payload["decision"] == "ROLLBACK"
        assert payload["passed"] is False
        assert any(r["code"] == expected_code for r in payload["reasons"])
        assert "[ROLLBACK]" in payload["markdown_summary"]


def test_rollback_gate_fails_closed_on_missing_baseline_tier_mismatch_and_bad_sig(
    tmp_path: Path,
) -> None:
    key = _ephemeral_key(tmp_path)
    metrics = ProvenanceMetrics(10.0, 1_000_000, 1e-7, 1, 50.0)
    baseline_path = tmp_path / "golden.json"
    candidate_path = tmp_path / "candidate.json"
    _write_receipt(baseline_path, key_path=key, metrics=metrics, tier=EpistemicTier.T1_HOST_MOCK)
    _write_receipt(candidate_path, key_path=key, metrics=metrics, tier=EpistemicTier.T1_HOST_MOCK)

    # 1. Missing golden baseline -> fail closed (ROLLBACK, exit 1).
    res_missing = evaluate_rollback_gate_files(tmp_path / "does_not_exist.json", candidate_path)
    assert res_missing.decision == "ROLLBACK"
    assert res_missing.exit_code == 1
    assert any(r.code == "missing_baseline" for r in res_missing.reasons)

    # 2. Mismatched epistemic tier (T1 vs T2) -> fail closed.
    tier2_candidate = tmp_path / "candidate_t2.json"
    _write_receipt(tier2_candidate, key_path=key, metrics=metrics, tier=EpistemicTier.T2_SIMULATOR)
    res_tier = evaluate_rollback_gate_files(baseline_path, tier2_candidate)
    assert res_tier.decision == "ROLLBACK"
    assert res_tier.exit_code == 1
    assert any(r.code == "epistemic_tier_mismatch" for r in res_tier.reasons)

    # 3. Tampered candidate signature -> fail closed.
    tampered_doc = json.loads(candidate_path.read_text(encoding="utf-8"))
    orig_sig = tampered_doc["signature"]["signature_hex"]
    tampered_doc["signature"]["signature_hex"] = ("0" if orig_sig[0] != "0" else "1") + orig_sig[1:]
    tampered_cand = tmp_path / "tampered_cand.json"
    tampered_cand.write_text(json.dumps(tampered_doc), encoding="utf-8")
    res_bad_sig = evaluate_rollback_gate_files(baseline_path, tampered_cand, strict_canonical=False)
    assert res_bad_sig.decision == "ROLLBACK"
    assert res_bad_sig.exit_code == 1
    assert any(r.code == "invalid_candidate_receipt" for r in res_bad_sig.reasons)

    # 4. Invalid negative threshold config -> fail closed.
    res_bad_cfg = evaluate_rollback_gate_files(
        baseline_path,
        candidate_path,
        thresholds=RollbackThresholds(max_latency_regression_pct=-1.0),
    )
    assert res_bad_cfg.decision == "ROLLBACK"
    assert res_bad_cfg.exit_code == 1
    assert any(r.code == "invalid_thresholds" for r in res_bad_cfg.reasons)
