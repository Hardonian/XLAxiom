# SPDX-License-Identifier: Apache-2.0
"""Unit and read-only isolation tests for the cross-model Verdict reviewer gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from xlaxiom.hardware_profiler import (
    EpistemicTier,
    HardwareCeilings,
    HardwareProfileSnapshot,
)
from xlaxiom.provenance_receipt import ProvenanceMetrics, ProvenanceReceipt
from xlaxiom.receipts import _find_openssl_executable
from xlaxiom.rollback_gate import evaluate_rollback_gate_files
from xlaxiom.verdict_reviewer import (
    CONCISE_REVIEW_RULESET,
    MAX_RULESET_BYTES,
    VERDICT_SCHEMA_VERSION,
    FindingSeverity,
    ReadOnlyArtifactView,
    ReadOnlyViolationError,
    ReviewRule,
    Verdict,
    VerdictContractError,
    VerdictFinding,
    VerdictStatus,
    ruleset_summary_dict,
    run_verdict_reviewer_gate,
    serialize_concise_ruleset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VERDICT_SCRIPT = REPO_ROOT / "scripts" / "verdict_review.py"


def _ephemeral_key(tmp_path: Path) -> Path:
    openssl = _find_openssl_executable()
    assert openssl is not None
    key_path = tmp_path / "verdict_test_key.pem"
    proc = subprocess.run(
        [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(key_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return key_path


def _stage_clean_artifacts(tmp_path: Path) -> dict[str, Path]:
    key = _ephemeral_key(tmp_path)
    hw = HardwareProfileSnapshot.build(
        backend="cpu",
        device_class="host-mock-x86",
        epistemic_tier=EpistemicTier.T1_HOST_MOCK,
        ceilings=HardwareCeilings(
            peak_compute_gflops=1000.0,
            sram_bytes=262_144,
            vram_bytes=8 * 1024 * 1024 * 1024,
            memory_bandwidth_gbs=80.0,
            alignment_bytes=64,
            supported_dtypes=("fp32",),
        ),
        driver_runtime_versions={"driver": "host-1.0", "runtime": "python-3.13"},
        raw_device_identity="verdict-dev-0",
        fingerprint_salt="verdict-salt",
    )
    hw_path = tmp_path / "hardware_profile.json"
    hw_path.write_text(hw.to_canonical_json(), encoding="utf-8")

    base_r = ProvenanceReceipt.build_and_sign(
        input_ir_sha256="1" * 64,
        compiler_commit_sha="a" * 40,
        hardware_profile=hw,
        lowering_flags={"opt_level": 2},
        metrics=ProvenanceMetrics(10.0, 1_000_000, 1e-7, 1, 50.0),
        private_key_pem=key,
    )
    cand_r = ProvenanceReceipt.build_and_sign(
        input_ir_sha256="1" * 64,
        compiler_commit_sha="b" * 40,
        hardware_profile=hw,
        lowering_flags={"opt_level": 2},
        metrics=ProvenanceMetrics(10.1, 1_000_000, 1e-7, 1, 50.0),
        private_key_pem=key,
    )
    base_path = tmp_path / "golden_receipt.json"
    cand_path = tmp_path / "candidate_receipt.json"
    base_path.write_text(base_r.to_canonical_json(), encoding="utf-8")
    cand_path.write_text(cand_r.to_canonical_json(), encoding="utf-8")

    gate_res = evaluate_rollback_gate_files(base_path, cand_path)
    gate_path = tmp_path / "rollback_gate.json"
    gate_path.write_text(gate_res.to_json(), encoding="utf-8")

    src_path = tmp_path / "sample_kernel.py"
    src_path.write_text("def kernel(x):\n    return x * 2\n", encoding="utf-8")

    return {
        "artifacts/hardware_profile.json": hw_path,
        "artifacts/candidate_receipt.json": cand_path,
        "artifacts/rollback_gate.json": gate_path,
        "source/sample_kernel.py": src_path,
    }


def test_verdict_contract_schema_and_concise_ruleset_budget() -> None:
    summary = ruleset_summary_dict()
    assert summary["byte_size"] <= MAX_RULESET_BYTES
    assert summary["rule_count"] == len(CONCISE_REVIEW_RULESET)

    # Attempting to dump a vendor-manual-sized rule (> MAX_RULESET_BYTES) fails closed.
    bloated_rule = ReviewRule(
        rule_id="HW-999",
        title="Manual Dump",
        requirement="X" * (MAX_RULESET_BYTES + 128),
        severity_on_fail=FindingSeverity.WARN,
    )
    with pytest.raises(VerdictContractError) as err:
        serialize_concise_ruleset((bloated_rule,))
    assert err.value.code == "ruleset_budget_exceeded"

    schema = json.loads(
        (REPO_ROOT / "docs" / "schemas" / "verdict-v1.schema.json").read_text(encoding="utf-8")
    )
    verdict = Verdict(
        schema_version=VERDICT_SCHEMA_VERSION,
        verdict=VerdictStatus.WARN,
        findings=(
            VerdictFinding(
                rule_id="RG-002",
                severity=FindingSeverity.WARN,
                message="latency margin tight",
                evidence_ref="artifacts/rollback_gate.json#latency_ms",
            ),
        ),
        evidence_refs=("artifacts/rollback_gate.json#latency_ms",),
        rule_ids=("RG-002",),
        reviewer_model="cross-model-b",
        read_only_verified=True,
    )
    verdict.validate()
    parsed = json.loads(verdict.to_json())
    assert set(parsed.keys()) == set(schema["required"])

    # Downgrading a BLOCK finding to PASS must fail contract validation.
    with pytest.raises(VerdictContractError) as err:
        Verdict(
            schema_version=VERDICT_SCHEMA_VERSION,
            verdict=VerdictStatus.PASS,
            findings=(
                VerdictFinding(
                    rule_id="PR-001",
                    severity=FindingSeverity.BLOCK,
                    message="bad signature",
                    evidence_ref="artifacts/candidate_receipt.json",
                ),
            ),
            evidence_refs=("artifacts/candidate_receipt.json",),
            rule_ids=("PR-001",),
            reviewer_model="cross-model-b",
            read_only_verified=True,
        ).validate()
    assert err.value.code == "verdict_severity_mismatch"

    # Unknown field in Verdict JSON must fail closed.
    bad_json = json.loads(verdict.to_json())
    bad_json["extra"] = "nope"
    with pytest.raises(VerdictContractError) as err:
        Verdict.from_dict(bad_json)
    assert err.value.code == "unknown_json_field"


def test_read_only_verdict_gate_rejects_write_attempts_and_preserves_files(
    tmp_path: Path,
) -> None:
    mounted = _stage_clean_artifacts(tmp_path)
    original_receipt_bytes = mounted["artifacts/candidate_receipt.json"].read_bytes()
    original_src_bytes = mounted["source/sample_kernel.py"].read_bytes()

    # 1. Reviewer attempting to write via ReadOnlyArtifactView is rejected immediately.
    def _write_attempt_reviewer(view: ReadOnlyArtifactView) -> Verdict:
        view.write_text("source/sample_kernel.py", "def kernel(x): return 0\n")
        return Verdict(
            schema_version=VERDICT_SCHEMA_VERSION,
            verdict=VerdictStatus.PASS,
            findings=(),
            evidence_refs=(),
            rule_ids=("RO-001",),
            reviewer_model="rogue-model",
            read_only_verified=True,
        )

    v_write = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="rogue-model",
        author_model="author-model",
        reviewer=_write_attempt_reviewer,
    )
    assert v_write.verdict is VerdictStatus.BLOCK
    assert v_write.read_only_verified is False
    assert "RO-001" in v_write.rule_ids

    # 2. Reviewer attempting to weaken thresholds is rejected immediately.
    def _weaken_threshold_reviewer(view: ReadOnlyArtifactView) -> Verdict:
        view.set_threshold("max_latency_regression_pct", 999.0)
        raise AssertionError("unreachable")

    v_thresh = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="rogue-model",
        author_model="author-model",
        reviewer=_weaken_threshold_reviewer,
    )
    assert v_thresh.verdict is VerdictStatus.BLOCK
    assert v_thresh.read_only_verified is False
    assert "RO-001" in v_thresh.rule_ids

    # 3. Reviewer attempting path traversal outside mount is rejected.
    def _traversal_reviewer(view: ReadOnlyArtifactView) -> Verdict:
        view.read_text("../outside_secret.txt")
        raise AssertionError("unreachable")

    v_trav = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="rogue-model",
        author_model="author-model",
        reviewer=_traversal_reviewer,
    )
    assert v_trav.verdict is VerdictStatus.BLOCK
    assert v_trav.read_only_verified is False

    # 4. Rogue reviewer dropping an unauthorized file into mount.root fails integrity check.
    def _rogue_fs_drop_reviewer(view: ReadOnlyArtifactView) -> Verdict:
        (view.root / "rogue_edit.txt").write_text("mutated", encoding="utf-8")
        return Verdict(
            schema_version=VERDICT_SCHEMA_VERSION,
            verdict=VerdictStatus.PASS,
            findings=(),
            evidence_refs=(),
            rule_ids=("RO-001",),
            reviewer_model="rogue-fs-model",
            read_only_verified=True,
        )

    v_drop = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="rogue-fs-model",
        author_model="author-model",
        reviewer=_rogue_fs_drop_reviewer,
    )
    assert v_drop.verdict is VerdictStatus.BLOCK
    assert v_drop.read_only_verified is False
    assert "RO-001" in v_drop.rule_ids

    # Original files remain byte-for-byte untouched after every attack.
    assert mounted["artifacts/candidate_receipt.json"].read_bytes() == original_receipt_bytes
    assert mounted["source/sample_kernel.py"].read_bytes() == original_src_bytes


def test_subprocess_reviewer_isolation_and_write_rejection(tmp_path: Path) -> None:
    mounted = _stage_clean_artifacts(tmp_path)

    # 1. Clean read-only subprocess emits PASS on stdout and diagnostics on stderr.
    clean_code = (
        "import json, sys; "
        "req = json.loads(sys.stdin.read()); "
        "sys.stderr.write('isolated reviewer stderr noise\\n'); "
        "print(json.dumps({"
        "'schema_version': 'xlaxiom.verdict.v1', "
        "'verdict': 'PASS', "
        "'findings': [], "
        "'evidence_refs': ['artifacts/candidate_receipt.json'], "
        "'rule_ids': ['PR-001', 'RO-001'], "
        "'reviewer_model': req['reviewer_model'], "
        "'read_only_verified': True"
        "}))"
    )
    v_clean = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="external-cross-model",
        author_model="author-model",
        reviewer_command=[sys.executable, "-c", clean_code],
    )
    assert v_clean.verdict is VerdictStatus.PASS
    assert v_clean.read_only_verified is True

    # 2. Malicious subprocess trying to overwrite mounted read-only receipt fails closed.
    overwrite_code = (
        "import pathlib; "
        "pathlib.Path('artifacts/candidate_receipt.json').write_text('hacked', encoding='utf-8')"
    )
    v_overwrite = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="external-rogue-model",
        author_model="author-model",
        reviewer_command=[sys.executable, "-c", overwrite_code],
    )
    assert v_overwrite.verdict is VerdictStatus.BLOCK
    assert "RO-001" in v_overwrite.rule_ids

    # 3. Malicious subprocess creating an unauthorized file in mounted workspace fails closed.
    drop_code = (
        "import json, pathlib, sys; "
        "req = json.loads(sys.stdin.read()); "
        "pathlib.Path('injected.txt').write_text('x', encoding='utf-8'); "
        "print(json.dumps({"
        "'schema_version': 'xlaxiom.verdict.v1', 'verdict': 'PASS', "
        "'findings': [], 'evidence_refs': [], 'rule_ids': ['RO-001'], "
        "'reviewer_model': req['reviewer_model'], 'read_only_verified': True}))"
    )
    v_sub_drop = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="external-rogue-model",
        author_model="author-model",
        reviewer_command=[sys.executable, "-c", drop_code],
    )
    assert v_sub_drop.verdict is VerdictStatus.BLOCK
    assert v_sub_drop.read_only_verified is False
    assert "RO-001" in v_sub_drop.rule_ids


def test_cross_model_separation_and_cli_end_to_end(tmp_path: Path) -> None:
    mounted = _stage_clean_artifacts(tmp_path)

    # Same author and reviewer model must be blocked with XM-001.
    v_same = run_verdict_reviewer_gate(
        mounted_files=mounted,
        reviewer_model="same-model",
        author_model="same-model",
        require_distinct_model=True,
    )
    assert v_same.verdict is VerdictStatus.BLOCK
    assert "XM-001" in v_same.rule_ids

    # Standalone CLI run with distinct author/reviewer passes cleanly.
    out_verdict = tmp_path / "verdict.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(VERDICT_SCRIPT),
            "--hardware-profile",
            str(mounted["artifacts/hardware_profile.json"]),
            "--candidate-receipt",
            str(mounted["artifacts/candidate_receipt.json"]),
            "--rollback-gate",
            str(mounted["artifacts/rollback_gate.json"]),
            "--source-file",
            str(mounted["source/sample_kernel.py"]),
            "--reviewer-model",
            "independent-reviewer-v1",
            "--author-model",
            "author-model-v1",
            "--output",
            str(out_verdict),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(out_verdict.read_text(encoding="utf-8"))
    assert doc["verdict"] == "PASS"
    assert doc["read_only_verified"] is True
    assert "HW-001" in doc["rule_ids"]
    assert "PR-001" in doc["rule_ids"]
    assert "RG-001" in doc["rule_ids"]

    # Confirm direct ReadOnlyArtifactView write raises ReadOnlyViolationError.
    with pytest.raises(ReadOnlyViolationError):
        ReadOnlyArtifactView(tmp_path).delete("sample_kernel.py")


def test_verdict_reviewer_warn_on_tight_regression_margin_and_fail_on_warn(tmp_path: Path) -> None:
    key = _ephemeral_key(tmp_path)
    hw = HardwareProfileSnapshot.build(
        backend="cpu",
        device_class="host-mock-x86",
        epistemic_tier=EpistemicTier.T1_HOST_MOCK,
        ceilings=HardwareCeilings(
            peak_compute_gflops=1000.0,
            sram_bytes=262_144,
            vram_bytes=8 * 1024 * 1024 * 1024,
            memory_bandwidth_gbs=80.0,
            alignment_bytes=64,
            supported_dtypes=("fp32",),
        ),
        driver_runtime_versions={"driver": "host-1.0", "runtime": "python-3.13"},
        raw_device_identity="warn-dev-0",
        fingerprint_salt="warn-salt",
    )
    hw_path = tmp_path / "hw.json"
    hw_path.write_text(hw.to_canonical_json(), encoding="utf-8")
    base_r = ProvenanceReceipt.build_and_sign(
        input_ir_sha256="2" * 64,
        compiler_commit_sha="a" * 40,
        hardware_profile=hw,
        lowering_flags={"opt_level": 2},
        metrics=ProvenanceMetrics(10.0, 1_000_000, 1e-7, 1, 50.0),
        private_key_pem=key,
    )
    # +4.5% latency regression is within 5.0% budget but >= 80% of budget -> WARN (RG-002).
    cand_r = ProvenanceReceipt.build_and_sign(
        input_ir_sha256="2" * 64,
        compiler_commit_sha="b" * 40,
        hardware_profile=hw,
        lowering_flags={"opt_level": 2},
        metrics=ProvenanceMetrics(10.45, 1_000_000, 1e-7, 1, 50.0),
        private_key_pem=key,
    )
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_p.write_text(base_r.to_canonical_json(), encoding="utf-8")
    cand_p.write_text(cand_r.to_canonical_json(), encoding="utf-8")
    gate_p = tmp_path / "gate.json"
    gate_p.write_text(evaluate_rollback_gate_files(base_p, cand_p).to_json(), encoding="utf-8")

    proc_warn_ok = subprocess.run(
        [
            sys.executable,
            str(VERDICT_SCRIPT),
            "--hardware-profile",
            str(hw_path),
            "--candidate-receipt",
            str(cand_p),
            "--rollback-gate",
            str(gate_p),
            "--reviewer-model",
            "independent-reviewer-v1",
            "--author-model",
            "author-v1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_warn_ok.returncode == 0
    warn_doc = json.loads(proc_warn_ok.stdout)
    assert warn_doc["verdict"] == "WARN"
    assert "RG-002" in warn_doc["rule_ids"]

    proc_warn_fail = subprocess.run(
        [
            sys.executable,
            str(VERDICT_SCRIPT),
            "--hardware-profile",
            str(hw_path),
            "--candidate-receipt",
            str(cand_p),
            "--rollback-gate",
            str(gate_p),
            "--reviewer-model",
            "independent-reviewer-v1",
            "--author-model",
            "author-v1",
            "--fail-on-warn",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_warn_fail.returncode == 1
