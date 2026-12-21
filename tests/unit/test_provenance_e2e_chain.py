# SPDX-License-Identifier: Apache-2.0
"""End-to-end offline provenance chain tests: XLAxiom -> hardonian-core -> axiom-edge-lab.

Validates:
1. XLAxiom compiles and caches canonical MLIR and emits an `in-toto` v1 statement
   (`xlaxiom.paired-cache.v1`).
2. RFC 8785 (JCS) canonicalization and SHA-256 digest parity against `hardonian-core`
   canonical digest vectors.
3. `axiom-edge-lab` `AxiomReceiptV3` joins cleanly via `mlir_sha256` with explicit
   `SKIPPED_ENV` status when hardware execution is unavailable (never fabricating fields).
4. Any tampered byte in MLIR, digest, or version metadata fails closed with typed
   `ReceiptVerificationError` codes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from xlaxiom import interop
from xlaxiom.interop import (
    STABLEHLO_VERSION,
    CompiledWorkloadArtifact,
    IncrementalReceiptCache,
    compile_workload_with_receipt,
)
from xlaxiom.model import InputSpec, Node, Workload
from xlaxiom.receipts import (
    JsonValue,
    ReceiptVerificationError,
    parse_canonical_json,
    to_canonical_json,
    verify_receipt_json,
)

IN_TOTO_STATEMENT_V1 = "https://in-toto.io/Statement/v1"
PAIRED_CACHE_PREDICATE_TYPE = "https://github.com/Hardonian/XLAxiom/paired-cache/v1"
PAIRED_CACHE_SCHEMA_VERSION = "xlaxiom.paired-cache.v1"
AXIOM_RECEIPT_V3_SCHEMA = "axiom-edge-lab.AxiomReceiptV3"

# Golden JCS SHA-256 test vector for hardonian-core RFC 8785 canonicalization parity.
HARDONIAN_CORE_JCS_VECTOR: dict[str, JsonValue] = {
    "schema_version": "hardonian-core.jcs.v1",
    "mlir_sha256": "aa78d2d73d4b45d125aa3a661951f791891e1d1e5355f236193062b0436811a3",
    "stablehlo_version": STABLEHLO_VERSION,
    "allow_fast_math": False,
    "max_ulp": 0,
}
HARDONIAN_CORE_JCS_CANONICAL = (
    '{"allow_fast_math":false,"max_ulp":0,'
    '"mlir_sha256":"aa78d2d73d4b45d125aa3a661951f791891e1d1e5355f236193062b0436811a3",'
    '"schema_version":"hardonian-core.jcs.v1","stablehlo_version":"1.0.0"}'
)
HARDONIAN_CORE_JCS_SHA256 = hashlib.sha256(HARDONIAN_CORE_JCS_CANONICAL.encode("utf-8")).hexdigest()


def _sample_workload() -> Workload:
    return Workload(
        identifier="e2e-provenance-cse-dce",
        seed=42,
        inputs=(
            InputSpec("x", (8, 8), dtype="float32"),
            InputSpec("y", (8, 8), dtype="float32"),
        ),
        nodes=(
            Node("add", ("x", "y"), "sum_a"),
            Node("add", ("x", "y"), "sum_b"),
            Node("mul", ("sum_a", "sum_b"), "prod"),
            Node("neg", ("prod",), "dead_neg"),
        ),
        outputs=("prod",),
    )


def _build_in_toto_statement(artifact: CompiledWorkloadArtifact) -> dict[str, JsonValue]:
    digest = artifact.receipt.target_ir_sha256
    return {
        "_type": IN_TOTO_STATEMENT_V1,
        "subject": [{"name": "optimized.mlir", "digest": {"sha256": digest}}],
        "predicateType": PAIRED_CACHE_PREDICATE_TYPE,
        "predicate": {
            "schema_version": PAIRED_CACHE_SCHEMA_VERSION,
            "artifact_sha256": digest,
            "receipt_sha256": artifact.receipt.receipt_sha256,
            "merkle_root": artifact.receipt.merkle_root,
            "stablehlo_version": STABLEHLO_VERSION,
        },
    }


def _build_axiom_receipt_v3(
    artifact: CompiledWorkloadArtifact, *, in_toto_jcs_sha256: str
) -> dict[str, JsonValue]:
    """Construct an `axiom-edge-lab` AxiomReceiptV3 joined via `mlir_sha256`.

    When hardware execution is not run in this environment, hardware execution fields remain
    explicitly `None` with `hardware_execution_status = "SKIPPED_ENV"` (never fabricated).
    """
    return {
        "schema_version": AXIOM_RECEIPT_V3_SCHEMA,
        "mlir_sha256": artifact.receipt.target_ir_sha256,
        "xlaxiom_receipt_sha256": artifact.receipt.receipt_sha256,
        "in_toto_statement_sha256": in_toto_jcs_sha256,
        "stablehlo_version": STABLEHLO_VERSION,
        "hardware_execution_status": "SKIPPED_ENV",
        "hardware_device_latency_us": None,
        "hardware_peak_sram_bytes": None,
    }


def _verify_ecosystem_provenance_chain(
    *,
    optimized_mlir: str,
    receipt_json: str,
    in_toto_statement: dict[str, Any],
    axiom_receipt_v3: dict[str, Any],
    hmac_key: bytes,
) -> tuple[str, str]:
    """Fail-closed verifier for the XLAxiom -> hardonian-core -> axiom-edge-lab join."""
    computed_mlir_sha256 = hashlib.sha256(optimized_mlir.encode("utf-8")).hexdigest()

    # 1. Verify XLAxiom compilation receipt (RFC 8785 strict canonical + HMAC + target hash).
    receipt = verify_receipt_json(
        receipt_json,
        strict_canonical=True,
        expected_target_ir_sha256=computed_mlir_sha256,
        hmac_key=hmac_key,
        require_hmac=True,
    )

    # 2. Verify in-toto v1 statement envelope and RFC 8785 JCS canonicalization.
    if in_toto_statement.get("_type") != IN_TOTO_STATEMENT_V1:
        raise ReceiptVerificationError("schema_version_mismatch", "unexpected in-toto _type")
    if in_toto_statement.get("predicateType") != PAIRED_CACHE_PREDICATE_TYPE:
        raise ReceiptVerificationError(
            "schema_version_mismatch", "unexpected in-toto predicateType"
        )
    predicate = in_toto_statement.get("predicate")
    if not isinstance(predicate, dict):
        raise ReceiptVerificationError("json_type_mismatch", "predicate must be an object")
    if predicate.get("schema_version") != PAIRED_CACHE_SCHEMA_VERSION:
        raise ReceiptVerificationError(
            "schema_version_mismatch", "unexpected paired-cache schema_version"
        )
    if predicate.get("stablehlo_version") != STABLEHLO_VERSION:
        raise ReceiptVerificationError(
            "unsupported_stablehlo_version",
            f"unsupported statement stablehlo_version: {predicate.get('stablehlo_version')!r}",
        )

    subjects = in_toto_statement.get("subject")
    if not isinstance(subjects, list) or len(subjects) != 1 or not isinstance(subjects[0], dict):
        raise ReceiptVerificationError("json_type_mismatch", "expected single in-toto subject")
    subject_digest = subjects[0].get("digest")
    if not isinstance(subject_digest, dict):
        raise ReceiptVerificationError("json_type_mismatch", "subject.digest must be an object")
    stmt_mlir_sha = subject_digest.get("sha256")
    if (
        stmt_mlir_sha != computed_mlir_sha256
        or predicate.get("artifact_sha256") != computed_mlir_sha256
    ):
        raise ReceiptVerificationError(
            "mlir_sha256_mismatch",
            "in-toto statement digest does not match canonical optimized MLIR SHA-256",
        )
    if predicate.get("receipt_sha256") != receipt.receipt_sha256:
        raise ReceiptVerificationError(
            "receipt_hash_mismatch",
            "in-toto statement receipt_sha256 does not match verified compilation receipt",
        )
    if predicate.get("merkle_root") != receipt.merkle_root:
        raise ReceiptVerificationError(
            "merkle_root_mismatch",
            "in-toto statement merkle_root does not match verified compilation receipt",
        )

    canonical_stmt = to_canonical_json(in_toto_statement)
    parse_canonical_json(canonical_stmt)
    in_toto_jcs_sha256 = hashlib.sha256(canonical_stmt.encode("utf-8")).hexdigest()

    # 3. Verify axiom-edge-lab AxiomReceiptV3 join via mlir_sha256 without fabricated telemetry.
    if axiom_receipt_v3.get("schema_version") != AXIOM_RECEIPT_V3_SCHEMA:
        raise ReceiptVerificationError(
            "schema_version_mismatch", "unexpected AxiomReceiptV3 schema_version"
        )
    if axiom_receipt_v3.get("stablehlo_version") != STABLEHLO_VERSION:
        bad_ver = axiom_receipt_v3.get("stablehlo_version")
        raise ReceiptVerificationError(
            "unsupported_stablehlo_version",
            f"unsupported AxiomReceiptV3 stablehlo_version: {bad_ver!r}",
        )
    if axiom_receipt_v3.get("mlir_sha256") != computed_mlir_sha256:
        raise ReceiptVerificationError(
            "mlir_sha256_mismatch", "AxiomReceiptV3 mlir_sha256 join mismatch"
        )
    if axiom_receipt_v3.get("xlaxiom_receipt_sha256") != receipt.receipt_sha256:
        raise ReceiptVerificationError(
            "receipt_hash_mismatch", "AxiomReceiptV3 xlaxiom_receipt_sha256 mismatch"
        )
    if axiom_receipt_v3.get("in_toto_statement_sha256") != in_toto_jcs_sha256:
        raise ReceiptVerificationError(
            "statement_hash_mismatch", "AxiomReceiptV3 in-toto JCS SHA-256 mismatch"
        )
    if axiom_receipt_v3.get("hardware_execution_status") == "SKIPPED_ENV":
        if (
            axiom_receipt_v3.get("hardware_device_latency_us") is not None
            or axiom_receipt_v3.get("hardware_peak_sram_bytes") is not None
        ):
            raise ReceiptVerificationError(
                "fabricated_hardware_telemetry",
                "hardware telemetry must be null when hardware_execution_status is SKIPPED_ENV",
            )

    return computed_mlir_sha256, in_toto_jcs_sha256


def test_e2e_provenance_chain_jcs_parity_and_axiom_receipt_v3_join(tmp_path: Path) -> None:
    binary = interop.find_xlaxiom_compile_binary()
    assert binary is not None and binary.is_file()

    # Validate RFC 8785 JCS parity against hardonian-core golden vector.
    canonical_vector = to_canonical_json(HARDONIAN_CORE_JCS_VECTOR)
    assert canonical_vector == HARDONIAN_CORE_JCS_CANONICAL
    assert hashlib.sha256(canonical_vector.encode("utf-8")).hexdigest() == HARDONIAN_CORE_JCS_SHA256

    hmac_key = b"e2e-provenance-chain-test-key"
    workload = _sample_workload()
    compiled = compile_workload_with_receipt(
        workload,
        cache_dir=tmp_path,
        hmac_key=hmac_key,
        allow_python_fallback=False,
    )
    assert compiled.engine == "xlaxiom-compile-rust"
    assert compiled.cache_hit is False

    # Verify incremental cache roundtrip preserves identical provenance digests.
    cached = IncrementalReceiptCache(tmp_path).get(
        compiled.cache_key,
        expected_source_ir_sha256=compiled.receipt.source_ir_sha256,
        hmac_key=hmac_key,
        require_hmac=True,
    )
    assert cached is not None
    assert cached.receipt == compiled.receipt

    statement = _build_in_toto_statement(cached)
    in_toto_jcs_sha256 = hashlib.sha256(to_canonical_json(statement).encode("utf-8")).hexdigest()
    edge_receipt = _build_axiom_receipt_v3(cached, in_toto_jcs_sha256=in_toto_jcs_sha256)

    mlir_sha, stmt_sha = _verify_ecosystem_provenance_chain(
        optimized_mlir=cached.optimized_mlir,
        receipt_json=cached.receipt.to_canonical_json(),
        in_toto_statement=statement,
        axiom_receipt_v3=edge_receipt,
        hmac_key=hmac_key,
    )
    assert mlir_sha == cached.receipt.target_ir_sha256
    assert stmt_sha == in_toto_jcs_sha256
    assert edge_receipt["hardware_execution_status"] == "SKIPPED_ENV"
    assert edge_receipt["hardware_device_latency_us"] is None
    assert edge_receipt["hardware_peak_sram_bytes"] is None


def test_e2e_provenance_chain_tamper_matrix_fails_closed(tmp_path: Path) -> None:
    hmac_key = b"e2e-provenance-tamper-key"
    compiled = compile_workload_with_receipt(
        _sample_workload(),
        cache_dir=tmp_path,
        hmac_key=hmac_key,
        allow_python_fallback=False,
    )
    receipt_json = compiled.receipt.to_canonical_json()
    base_stmt = _build_in_toto_statement(compiled)
    stmt_sha = hashlib.sha256(to_canonical_json(base_stmt).encode("utf-8")).hexdigest()
    base_edge = _build_axiom_receipt_v3(compiled, in_toto_jcs_sha256=stmt_sha)

    # 1. Tamper 1 byte in optimized MLIR -> fails closed.
    with pytest.raises(ReceiptVerificationError) as err:
        _verify_ecosystem_provenance_chain(
            optimized_mlir=compiled.optimized_mlir + " ",
            receipt_json=receipt_json,
            in_toto_statement=base_stmt,
            axiom_receipt_v3=base_edge,
            hmac_key=hmac_key,
        )
    assert err.value.code == "target_hash_mismatch"

    # 2. Tamper 1 hex nibble in AxiomReceiptV3 mlir_sha256 -> fails closed.
    bad_edge_digest = dict(base_edge)
    orig = compiled.receipt.target_ir_sha256
    bad_edge_digest["mlir_sha256"] = ("0" if orig[0] != "0" else "1") + orig[1:]
    with pytest.raises(ReceiptVerificationError) as err:
        _verify_ecosystem_provenance_chain(
            optimized_mlir=compiled.optimized_mlir,
            receipt_json=receipt_json,
            in_toto_statement=base_stmt,
            axiom_receipt_v3=bad_edge_digest,
            hmac_key=hmac_key,
        )
    assert err.value.code == "mlir_sha256_mismatch"

    # 3. Tamper version metadata in in-toto statement -> fails closed.
    bad_stmt_ver: dict[str, Any] = {
        **base_stmt,
        "predicate": {**base_stmt["predicate"], "stablehlo_version": "2.0.0"},  # type: ignore[dict-item]
    }
    with pytest.raises(ReceiptVerificationError) as err:
        _verify_ecosystem_provenance_chain(
            optimized_mlir=compiled.optimized_mlir,
            receipt_json=receipt_json,
            in_toto_statement=bad_stmt_ver,
            axiom_receipt_v3=base_edge,
            hmac_key=hmac_key,
        )
    assert err.value.code == "unsupported_stablehlo_version"

    # 4. Tamper version metadata in AxiomReceiptV3 -> fails closed.
    bad_edge_ver = {**base_edge, "stablehlo_version": "2.0.0"}
    with pytest.raises(ReceiptVerificationError) as err:
        _verify_ecosystem_provenance_chain(
            optimized_mlir=compiled.optimized_mlir,
            receipt_json=receipt_json,
            in_toto_statement=base_stmt,
            axiom_receipt_v3=bad_edge_ver,
            hmac_key=hmac_key,
        )
    assert err.value.code == "unsupported_stablehlo_version"

    # 5. Fabricating hardware telemetry when SKIPPED_ENV -> fails closed.
    fabricated_edge = {**base_edge, "hardware_device_latency_us": 12.5}
    with pytest.raises(ReceiptVerificationError) as err:
        _verify_ecosystem_provenance_chain(
            optimized_mlir=compiled.optimized_mlir,
            receipt_json=receipt_json,
            in_toto_statement=base_stmt,
            axiom_receipt_v3=fabricated_edge,
            hmac_key=hmac_key,
        )
    assert err.value.code == "fabricated_hardware_telemetry"
