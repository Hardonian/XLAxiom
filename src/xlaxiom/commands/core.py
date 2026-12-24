# SPDX-License-Identifier: Apache-2.0
"""Core commands: everyday tensor/checkpoint verification and case workflows.

Parser registration only; handlers live in :mod:`xlaxiom.cli` so that
``xlaxiom.cli.<name>`` remains the single patchable location.
"""

from __future__ import annotations

import argparse

COMMANDS: tuple[str, ...] = (
    "doctor",
    "trace",
    "triage",
    "generate",
    "run",
    "diff",
    "lint-checkpoint",
    "quant-audit",
    "precision-audit",
    "ci-gate",
    "snapshot",
    "checkpoint-audit",
    "compare",
    "outcomes",
    "minimize",
    "reproduce",
    "report",
    "benchmark",
    "hlo",
)


def register(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # Resolved at call time (inside parser()) to avoid an import cycle and to keep
    # the original late-binding semantics for patched handlers.
    from ..cli import (  # noqa: PLC0415
        command_benchmark,
        command_checkpoint_audit,
        command_ci_gate,
        command_compare,
        command_diff,
        command_doctor,
        command_generate,
        command_hlo,
        command_lint_checkpoint,
        command_minimize,
        command_outcomes,
        command_precision_audit,
        command_quant_audit,
        command_report,
        command_reproduce,
        command_run,
        command_snapshot,
        command_trace,
        command_triage,
    )

    doctor_parser = commands.add_parser("doctor", help="inspect JAX/backend capabilities")
    doctor_parser.set_defaults(func=command_doctor)

    trace_parser = commands.add_parser(
        "trace", help="trace a JAX callable into a declarative workload"
    )
    trace_parser.add_argument(
        "--target", required=True, help="callable formatted as module:function"
    )
    trace_parser.add_argument(
        "--shapes", required=True, help="semi-colon separated shapes, e.g. '2,3;2,3'"
    )
    trace_parser.add_argument("--dtypes", help="comma-separated dtypes, e.g. 'float32,float32'")
    trace_parser.add_argument("--output", required=True, help="JSON workload output path")
    trace_parser.set_defaults(func=command_trace)

    triage_parser = commands.add_parser(
        "triage", help="format ready-to-file GitHub Issue markdown for upstream compilers"
    )
    triage_parser.add_argument("--case", required=True, help="path to case or reduced case JSON")
    triage_parser.add_argument(
        "--target",
        default="jax",
        choices=("jax", "pytorch", "openxla", "tpu"),
        help="target compiler tracker",
    )

    triage_parser.add_argument("--output", help="optional markdown output file path")
    triage_parser.set_defaults(func=command_triage)
    generate_parser = commands.add_parser(
        "generate", help="create a deterministic declarative case"
    )
    generate_parser.add_argument("--seed", type=int, default=0)
    generate_parser.add_argument("--max-rank", type=int, choices=range(1, 7), default=2)
    generate_parser.add_argument("--max-nodes", type=int, default=8)
    generate_parser.add_argument(
        "--dtype", choices=("float32", "float64", "int32", "int64"), default="float32"
    )
    generate_parser.add_argument(
        "--input-mode",
        choices=(
            "random",
            "zeros",
            "ones",
            "finite_edges",
            "extreme_finite",
            "signed_zero",
            "nonfinite",
        ),
        default="finite_edges",
        help="deterministic input-value strategy for generated workloads",
    )
    generate_parser.add_argument(
        "--synthetic",
        action="store_true",
        help="create a visibly labelled synthetic discrepancy control",
    )
    generate_parser.add_argument(
        "--offset", type=float, default=0.125, help="test-only injected output offset"
    )
    generate_parser.add_argument("--output", default="case.json")
    generate_parser.set_defaults(func=command_generate)
    for name, handler, help_text in (("run", command_run, "execute one backend"),):
        subparser = commands.add_parser(name, help=help_text)
        subparser.add_argument("--case", required=True)
        subparser.add_argument(
            "--backend", choices=("numpy", "jax-eager", "jax-jit"), default="jax-jit"
        )
        subparser.set_defaults(func=handler)
    diff_parser = commands.add_parser(
        "diff", help="diagnostic tensor and checkpoint diff comparison"
    )
    diff_parser.add_argument("paths", nargs="*", help="positional paths: actual desired")
    diff_parser.add_argument("--actual", help="path to actual tensor or checkpoint")
    diff_parser.add_argument("--desired", help="path to desired tensor or checkpoint")
    diff_parser.add_argument("--rtol", type=float, default=1e-4, help="relative tolerance")
    diff_parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance")
    diff_parser.add_argument(
        "--top-k", type=int, default=10, help="number of top divergent layers to display"
    )
    diff_parser.add_argument(
        "--min-snr", type=float, default=None, help="minimum required SNR in dB"
    )
    diff_parser.add_argument(
        "--check-signed-zero", action="store_true", help="enforce signed zero equality"
    )
    diff_parser.add_argument(
        "--no-equal-nan",
        dest="equal_nan",
        action="store_false",
        default=True,
        help="treat NaNs as mismatches",
    )
    diff_parser.add_argument("--html", help="optional interactive HTML report path")
    diff_parser.add_argument("--output", help="optional output path")
    diff_parser.set_defaults(func=command_diff)

    lint_parser = commands.add_parser(
        "lint-checkpoint", help="sanity, safety, and latency-risk linter for model weights"
    )
    lint_parser.add_argument(
        "checkpoint", help="path to .safetensors, .npz, or checkpoint directory"
    )
    lint_parser.add_argument(
        "--fail-on-warning", action="store_true", help="fail on subnormal or dead weights"
    )
    lint_parser.add_argument("--output", help="optional output path for JSON report")
    lint_parser.set_defaults(func=command_lint_checkpoint)

    quant_parser = commands.add_parser("quant-audit", help="quantization precision-loss risk audit")
    quant_parser.add_argument(
        "target",
        nargs="?",
        help="path to tensor or checkpoint (.safetensors, .npz, .npy, dir)",
    )
    quant_parser.add_argument("--tensor", help="legacy path to .npy tensor")
    quant_parser.add_argument(
        "--dtype",
        default="fp8_e4m3",
        choices=["fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "int8", "bfloat16"],
        help="target precision format",
    )
    quant_parser.add_argument("--scale", type=float, help="custom scale factor")
    quant_parser.add_argument(
        "--percentile", type=float, default=99.9, help="percentile cutoff for scaling"
    )
    quant_parser.add_argument("--output", help="optional output path")
    quant_parser.set_defaults(func=command_quant_audit)

    precision_parser = commands.add_parser(
        "precision-audit",
        help="sound FP8 (E4M3/E5M2) and FP16/subnormal interval hazard audit",
    )
    precision_parser.add_argument("--case", required=True, help="case artifact JSON path")
    precision_parser.add_argument(
        "--input-min",
        type=float,
        default=-1.0,
        help="default lower scalar bound for workload inputs (default: -1.0)",
    )
    precision_parser.add_argument(
        "--input-max",
        type=float,
        default=1.0,
        help="default upper scalar bound for workload inputs (default: 1.0)",
    )
    precision_parser.add_argument(
        "--format",
        default="all",
        choices=("all", "fp8_e4m3", "fp8_e5m2", "fp16"),
        help="precision format to audit (default: all)",
    )
    precision_parser.add_argument(
        "--fail-on-critical",
        action="store_true",
        help="exit with code 1 if any critical overflow, NaN, or div-by-zero hazard is found",
    )
    precision_parser.add_argument("--output", help="optional JSON audit report output path")
    precision_parser.set_defaults(func=command_precision_audit)

    ci_gate_parser = commands.add_parser("ci-gate", help="continuous numerical regression gate")
    ci_gate_parser.add_argument("--actual", required=True, help="path to candidate .npy tensor")
    ci_gate_parser.add_argument("--desired", required=True, help="path to baseline .npy tensor")
    ci_gate_parser.add_argument("--rtol", type=float, default=1e-4, help="relative tolerance")
    ci_gate_parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance")
    ci_gate_parser.add_argument("--min-snr", type=float, default=20.0, help="minimum SNR in dB")
    ci_gate_parser.add_argument("--commit", help="Git commit SHA under test")
    ci_gate_parser.add_argument("--baseline-ref", default="main", help="reference branch name")
    ci_gate_parser.add_argument("--output", help="path to write PR comment markdown")
    ci_gate_parser.add_argument("--junit-xml", help="optional path to write JUnit XML test results")
    ci_gate_parser.set_defaults(func=command_ci_gate)

    snapshot_parser = commands.add_parser(
        "snapshot", help="golden file snapshot recording and checking"
    )
    snapshot_sub = snapshot_parser.add_subparsers(dest="snapshot_command", required=True)

    snap_rec = snapshot_sub.add_parser("record", help="record golden snapshot file")
    snap_rec.add_argument("--path", required=True, help="golden .npz destination path")
    snap_rec.add_argument(
        "--input", required=True, help="input tensor file (.npy, .npz, or checkpoint)"
    )
    snap_rec.set_defaults(func=command_snapshot)

    snap_chk = snapshot_sub.add_parser("check", help="verify tensor against golden file")
    snap_chk.add_argument("--path", required=True, help="golden .npz reference path")
    snap_chk.add_argument("--input", required=True, help="input tensor file to verify")
    snap_chk.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance")
    snap_chk.add_argument("--atol", type=float, default=1e-8, help="absolute tolerance")
    snap_chk.add_argument(
        "--max-ulp", type=float, default=None, help="maximum allowable ULP distance"
    )
    snap_chk.set_defaults(func=command_snapshot)

    checkpoint_parser = commands.add_parser(
        "checkpoint-audit", help="model checkpoint weight parity audit"
    )
    checkpoint_parser.add_argument("--baseline", required=True, help="path to baseline checkpoint")
    checkpoint_parser.add_argument(
        "--candidate", required=True, help="path to candidate checkpoint"
    )
    checkpoint_parser.add_argument("--rtol", type=float, default=1e-4, help="relative tolerance")
    checkpoint_parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance")
    checkpoint_parser.add_argument("--output", help="optional output json path")
    checkpoint_parser.set_defaults(func=command_checkpoint_audit)

    compare_parser = commands.add_parser("compare", help="compare NumPy and JAX executions")
    compare_parser.add_argument("--case", required=True)
    compare_parser.add_argument("--mode", choices=("jax-eager", "jax-jit", "jax-eager-vs-jit"))
    compare_parser.add_argument(
        "--inject", action="store_true", help="enable only the case's explicit synthetic control"
    )
    compare_parser.add_argument("--output")
    compare_parser.set_defaults(func=command_compare)
    outcomes_parser = commands.add_parser(
        "outcomes", help="compare terminal execution outcomes without comparing values"
    )
    outcomes_parser.add_argument("--case", required=True)
    outcomes_parser.add_argument(
        "--left-backend", choices=("numpy", "jax-eager", "jax-jit"), default="jax-eager"
    )
    outcomes_parser.add_argument(
        "--right-backend", choices=("numpy", "jax-eager", "jax-jit"), default="jax-jit"
    )
    outcomes_parser.add_argument("--output")
    outcomes_parser.set_defaults(func=command_outcomes)
    minimize_parser = commands.add_parser("minimize", help="failure-preserving workload reduction")
    minimize_parser.add_argument("--case", required=True)
    minimize_parser.add_argument("--output", required=True)
    minimize_parser.add_argument("--max-evaluations", type=int, default=64)
    minimize_parser.set_defaults(func=command_minimize)
    reproduce_parser = commands.add_parser(
        "reproduce", help="reexecute and evaluate the stored predicate"
    )
    reproduce_parser.add_argument("--case", required=True)
    reproduce_parser.add_argument(
        "--environment-evidence",
        help="validated environment JSON to bind to this reproduction record",
    )
    reproduce_parser.add_argument(
        "--output", help="write checksummed reproduction evidence JSON for readiness review"
    )
    reproduce_parser.set_defaults(func=command_reproduce)
    report_parser = commands.add_parser(
        "report", help="write JSON, Markdown, and offline HTML evidence reports"
    )
    report_parser.add_argument("--case", required=True)
    report_parser.add_argument("--output", required=True)
    report_parser.set_defaults(func=command_report)
    benchmark_parser = commands.add_parser("benchmark", help="bounded timing measurement")
    benchmark_parser.add_argument("--case", required=True)
    benchmark_parser.add_argument(
        "--backend", choices=("numpy", "jax-eager", "jax-jit"), default="jax-jit"
    )
    benchmark_parser.add_argument("--measurements", type=int, default=5, choices=range(1, 51))
    benchmark_parser.add_argument("--output", help="write a portable benchmark evidence record")
    benchmark_parser.add_argument(
        "--baseline", help="compare against a saved benchmark evidence record"
    )
    benchmark_parser.add_argument(
        "--max-relative-regression",
        type=float,
        default=0.2,
        help="maximum median slowdown fraction before reporting a regression",
    )
    benchmark_parser.set_defaults(func=command_benchmark)
    hlo_parser = commands.add_parser("hlo", help="export workload as StableHLO MLIR text dialect")
    hlo_parser.add_argument("--case", required=True, help="case artifact JSON path")
    hlo_parser.add_argument("--output", help="output .mlir file path")
    hlo_parser.add_argument(
        "--verify", action="store_true", help="verify MLIR syntax and SSA integrity"
    )
    hlo_parser.set_defaults(func=command_hlo)
