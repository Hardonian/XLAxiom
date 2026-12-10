# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

from xlaxiom.performance import compare_benchmarks

EXPECTED_WORKLOADS = {
    "core.sha256_ulp_64k",
    "ir.stablehlo_shardy_4pass_compile",
    "receipt.merkle_prove_verify",
    "pjrt_abi.sram_compile_execute",
}


def test_rust_benchmark_baseline_satisfies_performance_contract() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    baseline_path = repo_root / "benchmarks" / "baseline.json"
    raw = baseline_path.read_text(encoding="utf-8")

    assert "Users/" not in raw and "Users\\" not in raw
    data = json.loads(raw)

    assert data["schema_version"] == "xlaxiom.bench.v1"
    assert data["backend"] == "xlaxiom-rust-cpu"
    assert data["measurements"] == 15

    workloads = data["workloads"]
    assert isinstance(workloads, list)
    names = {entry["name"] for entry in workloads}
    assert names == EXPECTED_WORKLOADS

    for record in workloads:
        assert record["schema_version"] == "xlaxiom.bench.v1"
        assert record["backend"] == "xlaxiom-rust-cpu"
        assert record["measurements"] == 15
        digest = record["workload_sha256"]
        assert isinstance(digest, str) and len(digest) == 64
        assert all(ch in "0123456789abcdef" for ch in digest)
        assert record["median_ms"] > 0.0
        assert record["p95_ms"] >= record["median_ms"]
        assert record["ops_per_sec"] > 0.0
        assert record["peak_sram_bytes"] <= record["sram_budget_bytes"]
        assert record["heap_allocations_in_sram_path"] == 0
        if record["name"] == "pjrt_abi.sram_compile_execute":
            assert 0 < record["peak_sram_bytes"] <= record["sram_budget_bytes"]

        self_cmp = compare_benchmarks(record, record, max_relative_regression=3.0)
        assert self_cmp["classification"] == "pass"

        regressed = {**record, "median_ms": float(record["median_ms"]) * 4.5}
        reg_cmp = compare_benchmarks(record, regressed, max_relative_regression=3.0)
        assert reg_cmp["classification"] == "performance_regression"

        mismatched = {**record, "workload_sha256": "0" * 64}
        inc_cmp = compare_benchmarks(record, mismatched, max_relative_regression=3.0)
        assert inc_cmp["classification"] == "inconclusive"
