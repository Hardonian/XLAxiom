# SPDX-License-Identifier: Apache-2.0
"""Tests for model dtype probing, Rust xlaxiom-compile interop, and incremental receipt cache."""

from __future__ import annotations

import hashlib
import subprocess
import warnings
from pathlib import Path

import pytest

from xlaxiom import interop
from xlaxiom.interop import (
    CompiledWorkloadArtifact,
    IncrementalReceiptCache,
    compile_workload_with_receipt,
)
from xlaxiom.model import DTYPES, InputSpec, Node, Workload
from xlaxiom.receipts import ReceiptVerificationError, verify_receipt_json


def _cse_dce_workload() -> Workload:
    return Workload(
        identifier="interop-cse-dce",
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
            Node("abs", ("dead_neg",), "dead_abs"),
        ),
        outputs=("prod",),
    )


def test_workload_validate_emits_zero_warnings_on_divide_workloads() -> None:
    dtypes_to_check = ["float32", "float64", "float16", "int32"]
    if "bfloat16" in DTYPES:
        dtypes_to_check.append("bfloat16")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        for dtype in dtypes_to_check:
            workload = Workload(
                identifier=f"div-warning-free-{dtype}",
                seed=7,
                inputs=(
                    InputSpec("a", (4, 4), dtype=dtype),
                    InputSpec("b", (4, 4), dtype=dtype),
                ),
                nodes=(Node("div", ("a", "b"), "q"),),
                outputs=("q",),
            )
            workload.validate()

    assert caught == []


def test_rust_xlaxiom_compile_reduces_cse_dce_cost_and_verifies_receipt() -> None:
    binary = interop.find_xlaxiom_compile_binary()
    assert binary is not None and binary.is_file()

    workload = _cse_dce_workload()
    hmac_key = b"interop-test-hmac-key"
    artifact = compile_workload_with_receipt(workload, hmac_key=hmac_key)

    assert isinstance(artifact, CompiledWorkloadArtifact)
    assert artifact.engine == "xlaxiom-compile-rust"
    assert artifact.cache_hit is False
    assert artifact.workload_sha256 == workload.digest()
    assert artifact.cost_after.total_flops < artifact.cost_before.total_flops
    assert artifact.cost_after.peak_live_bytes <= artifact.cost_before.peak_live_bytes
    assert artifact.cost_after.op_count < artifact.cost_before.op_count

    expected_target_sha = hashlib.sha256(artifact.optimized_mlir.encode("utf-8")).hexdigest()
    verified = verify_receipt_json(
        artifact.receipt.to_canonical_json(),
        strict_canonical=True,
        expected_source_ir_sha256=artifact.receipt.source_ir_sha256,
        expected_target_ir_sha256=expected_target_sha,
        hmac_key=hmac_key,
        require_hmac=True,
    )
    assert verified == artifact.receipt
    assert verified.pass_count == 4


def test_rust_interop_handles_matmul_reduce_keepdims_broadcast_and_multi_output() -> None:
    workload = Workload(
        identifier="complex-rust-interop",
        seed=99,
        inputs=(
            InputSpec("lhs", (4, 8), dtype="float32"),
            InputSpec("rhs", (8, 16), dtype="float32"),
            InputSpec("bias", (1, 16), dtype="float32"),
        ),
        nodes=(
            Node("matmul", ("lhs", "rhs"), "mm"),
            Node("add", ("mm", "bias"), "biased"),
            Node("sum", ("biased",), "reduced", params={"axis": 0, "keepdims": True}),
            Node("transpose", ("mm",), "mm_t", params={"axes": [1, 0]}),
        ),
        outputs=("reduced", "mm_t"),
    )
    artifact = compile_workload_with_receipt(workload)
    assert artifact.engine == "xlaxiom-compile-rust"
    # Python cost_before and Rust cost_before must match identically for canonical MLIR.
    _, py_cost, _ = interop._emit_canonical_mlir_and_cost(workload)
    assert artifact.cost_before == py_cost
    # Matmul FLOPs = 2 * 4 * 16 * 8 = 1024; add = 64; reduce = 64 => 1152 total FLOPs.
    assert artifact.cost_before.total_flops == 2 * 4 * 16 * 8 + 4 * 16 + 4 * 16


def test_incremental_receipt_cache_hit_miss_and_fail_closed_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workload = _cse_dce_workload()
    hmac_key = b"cache-auth-key"

    first = compile_workload_with_receipt(workload, cache_dir=tmp_path, hmac_key=hmac_key)
    assert first.cache_hit is False
    assert first.engine == "xlaxiom-compile-rust"

    def fail_if_invoked(*args: object, **kwargs: object) -> object:
        raise AssertionError("subprocess.run must not be invoked on cache hit")

    monkeypatch.setattr(subprocess, "run", fail_if_invoked)

    second = compile_workload_with_receipt(workload, cache_dir=tmp_path, hmac_key=hmac_key)
    assert second.cache_hit is True
    assert second.engine == "xlaxiom-compile-rust"
    assert second.cache_key == first.cache_key
    assert second.receipt == first.receipt
    assert second.cost_after == first.cost_after

    # Corrupt a byte in the cached receipt digest and verify fail-closed ReceiptVerificationError.
    cache_file = tmp_path / f"{first.cache_key}.json"
    assert cache_file.is_file()
    raw = cache_file.read_text(encoding="utf-8")
    target = first.receipt.receipt_sha256
    flipped_ch = "0" if target[0] != "0" else "1"
    corrupted = raw.replace(target, flipped_ch + target[1:], 1)
    assert corrupted != raw
    cache_file.write_text(corrupted, encoding="utf-8")

    with pytest.raises(ReceiptVerificationError):
        compile_workload_with_receipt(workload, cache_dir=tmp_path, hmac_key=hmac_key)

    cache = IncrementalReceiptCache(tmp_path)
    with pytest.raises(ReceiptVerificationError):
        cache.get(
            first.cache_key,
            expected_source_ir_sha256=first.receipt.source_ir_sha256,
            hmac_key=hmac_key,
        )


def test_cache_get_rejects_modified_optimized_mlir(tmp_path: Path) -> None:
    artifact = compile_workload_with_receipt(_cse_dce_workload(), cache_dir=tmp_path)
    path = tmp_path / f"{artifact.cache_key}.json"
    raw = path.read_text(encoding="utf-8")
    modified = raw.replace('"optimized_mlir":"', '"optimized_mlir":"changed ', 1)
    assert modified != raw
    path.write_text(modified, encoding="utf-8")
    with pytest.raises(ReceiptVerificationError, match="target"):
        IncrementalReceiptCache(tmp_path).get(artifact.cache_key)


def test_python_fallback_when_rust_binary_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(interop, "find_xlaxiom_compile_binary", lambda: None)

    workload = _cse_dce_workload()
    hmac_key = b"fallback-hmac-key"

    with pytest.raises(FileNotFoundError):
        compile_workload_with_receipt(workload, allow_python_fallback=False)

    artifact = compile_workload_with_receipt(
        workload,
        cache_dir=tmp_path,
        hmac_key=hmac_key,
        allow_python_fallback=True,
    )
    assert artifact.engine == "python-fallback"
    assert artifact.cache_hit is False
    assert artifact.cost_before.total_flops > 0
    assert artifact.cost_before.peak_live_bytes > 0

    verified = verify_receipt_json(
        artifact.receipt.to_canonical_json(),
        strict_canonical=True,
        expected_source_ir_sha256=artifact.receipt.source_ir_sha256,
        expected_target_ir_sha256=hashlib.sha256(
            artifact.optimized_mlir.encode("utf-8")
        ).hexdigest(),
        hmac_key=hmac_key,
        require_hmac=True,
    )
    assert verified == artifact.receipt

    cached = compile_workload_with_receipt(
        workload,
        cache_dir=tmp_path,
        hmac_key=hmac_key,
        allow_python_fallback=False,
    )
    assert cached.cache_hit is True
    assert cached.engine == "python-fallback"
