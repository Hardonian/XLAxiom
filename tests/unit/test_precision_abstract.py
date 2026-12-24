# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sound FP8/FP16/subnormal abstract interpreter and `xlaxiom precision-audit`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from xlaxiom import interop
from xlaxiom.cli import main
from xlaxiom.model import InputSpec, Node, Workload
from xlaxiom.precision_abstract import (
    FP8_E4M3_MAX,
    FP8_E4M3_MIN_NORMAL,
    FP8_E5M2_MAX,
    FP8_E5M2_MIN_NORMAL,
    PRECISION_AUDIT_SCHEMA_VERSION,
    ScalarInterval,
    audit_workload_precision,
)
from xlaxiom.receipts import parse_canonical_json
from xlaxiom.storage import CaseArtifact, save_case


def _eval_workload_numpy(
    workload: Workload, inputs: dict[str, np.ndarray[object, np.dtype[np.float32]]]
) -> dict[str, np.ndarray[object, np.dtype[np.float32]]]:
    env = dict(inputs)
    with np.errstate(all="ignore"):
        for node in workload.nodes:
            op = node.op
            if op == "add":
                res = env[node.inputs[0]] + env[node.inputs[1]]
            elif op == "sub":
                res = env[node.inputs[0]] - env[node.inputs[1]]
            elif op == "mul":
                res = env[node.inputs[0]] * env[node.inputs[1]]
            elif op == "div":
                res = env[node.inputs[0]] / env[node.inputs[1]]
            elif op == "maximum":
                res = np.maximum(env[node.inputs[0]], env[node.inputs[1]])
            elif op == "minimum":
                res = np.minimum(env[node.inputs[0]], env[node.inputs[1]])
            elif op == "abs":
                res = np.abs(env[node.inputs[0]])
            elif op == "neg":
                res = -env[node.inputs[0]]
            elif op == "sqrt":
                res = np.sqrt(env[node.inputs[0]])
            elif op == "exp":
                res = np.exp(env[node.inputs[0]])
            elif op == "log":
                res = np.log(env[node.inputs[0]])
            elif op == "sin":
                res = np.sin(env[node.inputs[0]])
            elif op == "cos":
                res = np.cos(env[node.inputs[0]])
            elif op == "tanh":
                res = np.tanh(env[node.inputs[0]])
            elif op == "square":
                res = env[node.inputs[0]] * env[node.inputs[0]]
            else:
                raise AssertionError(f"unexpected op {op}")
            env[node.output] = np.asarray(res, dtype=np.float32)
    return env


def test_fp8_e4m3_e5m2_fp16_thresholds_and_hazard_classification() -> None:
    assert FP8_E4M3_MAX == 448.0
    assert FP8_E4M3_MIN_NORMAL == 2.0**-6
    assert FP8_E5M2_MAX == 57344.0
    assert FP8_E5M2_MIN_NORMAL == 2.0**-14

    workload = Workload(
        identifier="fp8-hazard-probe",
        seed=1,
        inputs=(
            InputSpec("x", (4,), dtype="float32"),
            InputSpec("y", (4,), dtype="float32"),
        ),
        nodes=(
            Node("mul", ("x", "y"), "prod"),
            Node("sqrt", ("x",), "root"),
            Node("div", ("y", "x"), "quot"),
        ),
        outputs=("prod", "root", "quot"),
    )
    report = audit_workload_precision(
        workload,
        input_bounds={"x": (-2.0, 2.0), "y": (250.0, 300.0)},
    )
    assert report.schema_version == PRECISION_AUDIT_SCHEMA_VERSION
    assert report.critical_hazards > 0
    assert report.warning_hazards > 0

    # prod in [-600, 600] overflows FP8 E4M3 (448) but NOT FP8 E5M2 (57344) or FP16 (65504).
    assert any(
        h.node_output == "prod" and h.format == "fp8_e4m3" and h.kind == "overflow"
        for h in report.hazards
    )
    assert not any(
        h.node_output == "prod" and h.format == "fp8_e5m2" and h.kind == "overflow"
        for h in report.hazards
    )
    assert any(h.node_output == "root" and h.kind == "nan_propagation" for h in report.hazards)
    assert any(h.node_output == "quot" and h.kind == "division_by_zero" for h in report.hazards)


def test_zero_false_negatives_across_1200_randomized_concrete_evaluations() -> None:
    rng = np.random.default_rng(20261224)
    ops = [
        "add",
        "sub",
        "mul",
        "div",
        "maximum",
        "minimum",
        "abs",
        "neg",
        "sqrt",
        "exp",
        "log",
        "sin",
        "cos",
        "tanh",
        "square",
    ]
    binary_ops = {"add", "sub", "mul", "div", "maximum", "minimum"}

    for case in range(1200):
        x_lo, x_hi = sorted(rng.uniform(-6.0, 6.0, size=2).tolist())
        y_lo, y_hi = sorted(rng.uniform(-6.0, 6.0, size=2).tolist())

        avail = ["x", "y"]
        nodes: list[Node] = []
        depth = int(rng.integers(3, 8))
        for step in range(depth):
            op = ops[int(rng.integers(0, len(ops)))]
            out_name = f"n{step}"
            if op in binary_ops:
                lhs = avail[int(rng.integers(0, len(avail)))]
                rhs = avail[int(rng.integers(0, len(avail)))]
                nodes.append(Node(op, (lhs, rhs), out_name))
            else:
                inp = avail[int(rng.integers(0, len(avail)))]
                nodes.append(Node(op, (inp,), out_name))
            avail.append(out_name)

        workload = Workload(
            identifier=f"rand-abs-{case}",
            seed=case,
            inputs=(
                InputSpec("x", (6,), dtype="float32"),
                InputSpec("y", (6,), dtype="float32"),
            ),
            nodes=tuple(nodes),
            outputs=(avail[-1],),
        )
        report = audit_workload_precision(
            workload,
            input_bounds={"x": (x_lo, x_hi), "y": (y_lo, y_hi)},
        )

        x_samples = np.array(
            [x_lo, x_hi, *rng.uniform(x_lo, x_hi, size=4).tolist()], dtype=np.float32
        )
        y_samples = np.array(
            [y_lo, y_hi, *rng.uniform(y_lo, y_hi, size=4).tolist()], dtype=np.float32
        )
        concrete = _eval_workload_numpy(workload, {"x": x_samples, "y": y_samples})
        out_iv: ScalarInterval = report.intervals[avail[-1]]
        for val in concrete[avail[-1]]:
            assert out_iv.contains_value(float(val)), (
                f"False negative on case {case}: concrete {val!r} escaped {out_iv}"
            )


def test_cli_precision_audit_and_rust_compile_precision_hazards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workload = Workload(
        identifier="cli-precision-audit",
        seed=7,
        inputs=(
            InputSpec("x", (4,), dtype="float32"),
            InputSpec("y", (4,), dtype="float32"),
        ),
        nodes=(
            Node("exp", ("x",), "e"),
            Node("div", ("e", "y"), "q"),
        ),
        outputs=("q",),
    )
    case_path = save_case(
        tmp_path / "case.json", CaseArtifact(workload=workload, provenance="test")
    )
    out_path = tmp_path / "audit.json"

    rc = main(
        [
            "precision-audit",
            "--case",
            str(case_path),
            "--input-min",
            "-2.0",
            "--input-max",
            "8.0",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == PRECISION_AUDIT_SCHEMA_VERSION
    assert payload["critical_hazards"] > 0
    assert out_path.is_file()

    # --fail-on-critical returns exit code 1 when critical hazards exist.
    rc_fail = main(
        [
            "precision-audit",
            "--case",
            str(case_path),
            "--input-min",
            "-2.0",
            "--input-max",
            "8.0",
            "--fail-on-critical",
        ]
    )
    assert rc_fail == 1
    capsys.readouterr()

    # Rust `xlaxiom-compile` JSON output also exposes `precision_hazards`.
    binary = interop.find_xlaxiom_compile_binary()
    assert binary is not None and binary.is_file()
    canonical_mlir, _, _ = interop._emit_canonical_mlir_and_cost(workload)
    proc = subprocess.run(
        [str(binary), "--mlir", "-"],
        input=canonical_mlir.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    parsed = parse_canonical_json(proc.stdout.decode("utf-8").strip())
    assert isinstance(parsed, dict)
    assert "precision_hazards" in parsed
    ph = parsed["precision_hazards"]
    assert isinstance(ph, dict)
    assert int(ph["critical_hazards"]) > 0
    assert isinstance(ph["hazards"], list) and len(ph["hazards"]) > 0
